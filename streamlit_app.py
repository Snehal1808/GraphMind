from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math

import numpy as np
import streamlit as st
import torch
from torch_geometric.data import Data, Batch
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, rdMolDescriptors
from rdkit.Chem.rdchem import HybridizationType, BondType, BondStereo

from graphmind.models.gcn import GCNGraphPredictor
from graphmind.models.mpnn import MPNNGraphPredictor


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
BBBP_PATH = MODEL_DIR / "bbbp_gcn.pt"
ESOL_PATH = MODEL_DIR / "esol_mpnn.pt"
DEVICE = torch.device("cpu")


# These categorical vocabularies and feature functions intentionally mirror
# Phase 1 exactly. Do not reorder or resize these fields without retraining.
ATOM_NUMBERS = list(range(1, 101)) + [0]
DEGREES = list(range(0, 6)) + [6]
FORMAL_CHARGES = [-2, -1, 0, 1, 2, 3]
HYBRIDIZATIONS = [
    HybridizationType.SP, HybridizationType.SP2, HybridizationType.SP3,
    HybridizationType.SP3D, HybridizationType.SP3D2, HybridizationType.UNSPECIFIED,
]
BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC]
BOND_STEREO = [
    BondStereo.STEREONONE, BondStereo.STEREOANY, BondStereo.STEREOZ,
    BondStereo.STEREOE, BondStereo.STEREOCIS, BondStereo.STEREOTRANS,
]


def one_hot_index(value, choices):
    out = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    out[idx] = 1.0
    return out


def atom_features(atom):
    atomic_num = atom.GetAtomicNum()
    atomic_choice = atomic_num if atomic_num in ATOM_NUMBERS[:-1] else 0
    return (
        one_hot_index(atomic_choice, ATOM_NUMBERS)
        + one_hot_index(atom.GetTotalDegree(), DEGREES)
        + one_hot_index(atom.GetFormalCharge(), FORMAL_CHARGES)
        + one_hot_index(atom.GetHybridization(), HYBRIDIZATIONS)
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetTotalNumHs()),
            float(atom.GetMass()) / 200.0,
        ]
    )


def bond_features(bond):
    return (
        one_hot_index(bond.GetBondType(), BOND_TYPES)
        + one_hot_index(bond.GetStereo(), BOND_STEREO)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )


def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit could not parse this SMILES string.")
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
    edges, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = bond_features(bond)
        edges.extend([[i, j], [j, i]])
        edge_attrs.extend([feat, feat])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 14), dtype=torch.float)
    if x.shape[1] != 128 or edge_attr.shape[1] != 14:
        raise RuntimeError(f"Feature schema mismatch: atom={x.shape[1]}, bond={edge_attr.shape[1]}. Expected 128 and 14.")
    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=mol.GetNumAtoms())
    return mol, graph


@st.cache_resource(show_spinner="Loading molecular models…")
def load_models():
    missing = [str(p.relative_to(ROOT)) for p in (BBBP_PATH, ESOL_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Model checkpoints are missing: " + ", ".join(missing)
            + ". Add bbbp_gcn.pt and esol_mpnn.pt to the repository's models/ folder."
        )
    bbbp_ckpt = torch.load(BBBP_PATH, map_location="cpu", weights_only=False)
    esol_ckpt = torch.load(ESOL_PATH, map_location="cpu", weights_only=False)
    if bbbp_ckpt.get("dataset") != "BBBP" or bbbp_ckpt.get("task") != "classification":
        raise ValueError("The BBBP checkpoint metadata does not match the expected classification model.")
    if esol_ckpt.get("dataset") != "ESOL" or esol_ckpt.get("task") != "regression":
        raise ValueError("The ESOL checkpoint metadata does not match the expected regression model.")
    if int(bbbp_ckpt["atom_dim"]) != 128 or int(esol_ckpt["atom_dim"]) != 128:
        raise ValueError("Checkpoint atom feature dimensions do not match the Phase 1 schema.")
    if int(esol_ckpt.get("config", {}).get("edge_dim", -1)) != 14:
        raise ValueError("Checkpoint bond feature dimension does not match the Phase 1 schema.")

    bbbp = GCNGraphPredictor(
        atom_dim=int(bbbp_ckpt["atom_dim"]), hidden_dim=int(bbbp_ckpt["hidden_dim"]),
        num_layers=int(bbbp_ckpt["num_layers"]), dropout=float(bbbp_ckpt["dropout"]),
        task=bbbp_ckpt["task"], pooling=bbbp_ckpt["pooling"],
    )
    esol = MPNNGraphPredictor(
        atom_dim=int(esol_ckpt["atom_dim"]), edge_dim=int(esol_ckpt["config"]["edge_dim"]),
        hidden_dim=int(esol_ckpt["hidden_dim"]), num_layers=int(esol_ckpt["num_layers"]),
        dropout=float(esol_ckpt["dropout"]), task=esol_ckpt["task"], pooling=esol_ckpt["pooling"],
    )
    bbbp.load_state_dict(bbbp_ckpt["state_dict"], strict=True)
    esol.load_state_dict(esol_ckpt["state_dict"], strict=True)
    bbbp.eval()
    esol.eval()
    return bbbp.to(DEVICE), esol.to(DEVICE)


@torch.no_grad()
def predict(model, graph):
    graph = deepcopy(graph)
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    batch = Batch.from_data_list([graph]).to(DEVICE)
    return float(model(batch).reshape(-1)[0].cpu())


@torch.no_grad()
def occlusion_scores(model, graph, task):
    base = predict(model, graph)
    atom_scores = []
    for idx in range(graph.num_nodes):
        masked = deepcopy(graph)
        masked.x[idx] = 0
        value = predict(model, masked)
        atom_scores.append((idx, abs(value - base), value))
    bond_scores = []
    pairs = {}
    for edge_idx, (src, dst) in enumerate(graph.edge_index.t().tolist()):
        pairs.setdefault((min(src, dst), max(src, dst)), []).append(edge_idx)
    for (a, b), edge_ids in pairs.items():
        keep = torch.ones(graph.edge_index.size(1), dtype=torch.bool)
        keep[edge_ids] = False
        masked = deepcopy(graph)
        masked.edge_index = masked.edge_index[:, keep]
        masked.edge_attr = masked.edge_attr[keep]
        value = predict(model, masked)
        bond_scores.append((a, b, abs(value - base), value))
    atom_scores.sort(key=lambda item: item[1], reverse=True)
    bond_scores.sort(key=lambda item: item[2], reverse=True)
    return base, atom_scores, bond_scores


def molecular_descriptors(mol):
    return {
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular weight": float(Descriptors.MolWt(mol)),
        "cLogP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "H-bond donors": int(Descriptors.NumHDonors(mol)),
        "H-bond acceptors": int(Descriptors.NumHAcceptors(mol)),
    }


def draw_molecule(mol, atom_scores=None, bond_scores=None, size=(680, 420)):
    atom_highlights, bond_highlights = [], []
    atom_radii = {}
    bond_widths = {}
    if atom_scores:
        top = atom_scores[: min(8, len(atom_scores))]
        max_score = max((item[1] for item in top), default=0.0) or 1.0
        for idx, score, _ in top:
            atom_highlights.append(idx)
            atom_radii[idx] = 0.25 + 0.18 * score / max_score
    if bond_scores:
        top_bonds = bond_scores[: min(8, len(bond_scores))]
        for a, b, score, _ in top_bonds:
            bond = mol.GetBondBetweenAtoms(int(a), int(b))
            if bond is not None:
                bond_highlights.append(bond.GetIdx())
                bond_widths[bond.GetIdx()] = 3
    return Draw.MolToImage(
        mol, size=size, highlightAtoms=atom_highlights, highlightBonds=bond_highlights,
        highlightAtomRadii=atom_radii, highlightBondWidthMultipliers=bond_widths,
    )


st.set_page_config(page_title="GraphMind | Molecular Intelligence", page_icon="🧬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
.hero {padding: 1.5rem 1.7rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px; margin-bottom: 1.2rem;}
.muted {opacity: .72; font-size: .92rem;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); padding: 14px; border-radius: 14px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🧬 GraphMind</h1><p class="muted">Molecular property prediction powered by graph neural networks</p><p>Explore BBBP classification and ESOL solubility estimates from a molecular SMILES representation, with perturbation-based model sensitivity views.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("About GraphMind")
    st.write("A research-oriented molecular machine-learning demonstration using graph representations and trained GNN models.")
    st.divider()
    st.caption("Models: BBBP GCN · ESOL edge-aware MPNN")
    st.caption("Inference runs on CPU. No retraining occurs in this app.")
    st.caption("Benchmark datasets: BBBP · ESOL")

try:
    bbbp_model, esol_model = load_models()
    st.success("Both trained models loaded successfully.")
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.info("Deployment setup: place the two checkpoint files from the Phase 9 bundle in the repository's models/ directory, then redeploy.")
    st.stop()

examples = {
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Ethanol": "CCO",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
}

with st.expander("Benchmark performance and validation", expanded=False):
    st.markdown("**Original scaffold-split benchmark results**")
    st.markdown("| Task / model | Test metrics |\n|---|---|\n| BBBP · GCN | ROC-AUC 0.8966 · PR-AUC 0.9614 · F1 0.9060 · Accuracy 85.24% |\n| ESOL · Edge-aware MPNN | MAE 0.5262 · RMSE 0.7623 · R² 0.8228 |")
    st.markdown("**Phase 8 repeated-run robustness (6 runs per task)**")
    st.markdown("| Task / model | Mean ± standard deviation |\n|---|---|\n| BBBP · GCN | ROC-AUC 0.8782 ± 0.0137 · PR-AUC 0.9465 ± 0.0098 |\n| ESOL · Edge-aware MPNN | MAE 0.7155 ± 0.0915 · RMSE 0.9631 ± 0.1205 · R² 0.7994 ± 0.0511 |")
    st.caption("The original results use one fixed scaffold split. Phase 8 uses six repeated runs per task with different scaffold partitions and initializations; its mean ± standard deviation are descriptive stability summaries, not confidence intervals. These benchmark results do not establish performance on arbitrary external molecules.")
chosen = st.selectbox("Try an example molecule", ["Custom SMILES"] + list(examples.keys()))
default_smiles = examples.get(chosen, "CCO")
smiles = st.text_input("Molecular SMILES", value=default_smiles, help="Enter a valid SMILES string. Atom and bond features are generated using the Phase 1 feature schema.")
run = st.button("Analyze molecule", type="primary", use_container_width=True)

if run:
    try:
        mol, graph = smiles_to_graph(smiles.strip())
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if graph.num_nodes > 250:
            st.warning("This molecule has more than 250 atoms. Explainability can be computationally expensive.")
        with st.spinner("Computing molecular predictions…"):
            bbbp_raw = predict(bbbp_model, graph)
            bbbp_probability = 1.0 / (1.0 + math.exp(-max(min(bbbp_raw, 60), -60)))
            esol_value = predict(esol_model, graph)
            base_bbbp, bbbp_atoms, bbbp_bonds = occlusion_scores(bbbp_model, graph, "classification")
            base_esol, esol_atoms, esol_bonds = occlusion_scores(esol_model, graph, "regression")

        st.session_state["analysis"] = {
            "mol": mol, "graph": graph, "canonical": canonical,
            "descriptors": molecular_descriptors(mol),
            "bbbp_probability": bbbp_probability, "esol_value": esol_value,
            "bbbp_atoms": bbbp_atoms, "bbbp_bonds": bbbp_bonds,
            "esol_atoms": esol_atoms, "esol_bonds": esol_bonds,
        }
    except Exception as exc:
        st.error(f"Could not analyze this input: {exc}")
        st.stop()

result = st.session_state.get("analysis")
if result:
    st.divider()
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Molecular structure")
        st.image(draw_molecule(result["mol"]), use_container_width=True)
        st.caption(f"Canonical SMILES: {result['canonical']}")
        st.caption(f"{result['graph'].num_nodes} atoms · {result['graph'].edge_index.shape[1] // 2} chemical bonds")
        st.markdown("**Computed molecular descriptors**")
        d1, d2, d3 = st.columns(3)
        d1.metric("Formula", result["descriptors"]["Formula"])
        d2.metric("Molecular weight", f"{result['descriptors']['Molecular weight']:.2f} Da")
        d3.metric("cLogP", f"{result['descriptors']['cLogP']:.2f}")
        d4, d5, d6 = st.columns(3)
        d4.metric("TPSA", f"{result['descriptors']['TPSA']:.1f} Å²")
        d5.metric("H-bond donors", result["descriptors"]["H-bond donors"])
        d6.metric("H-bond acceptors", result["descriptors"]["H-bond acceptors"])
    with right:
        st.subheader("Predicted properties")
        st.metric("BBBP positive-class probability", f"{result['bbbp_probability']:.1%}")
        st.caption("Model probability estimate for the BBBP benchmark label; not a measured permeability value or necessarily a calibrated probability.")
        st.metric("ESOL predicted log solubility", f"{result['esol_value']:.3f}")
        st.caption("Predicted ESOL target value (log mol/L), not an experimental measurement.")
        st.info("These are benchmark-model estimates and should not be used for clinical, therapeutic, or compound-selection decisions without independent validation.")

    st.divider()
    st.subheader("Model sensitivity explanations")
    st.caption("Atom and bond importance are absolute changes in raw model output after feature masking or bond removal. They indicate model sensitivity, not causality or a validated chemical mechanism.")
    task_tab1, task_tab2 = st.tabs(["BBBP · GCN", "ESOL · MPNN"])
    for tab, prefix, atom_key, bond_key in [
        (task_tab1, "BBBP", "bbbp_atoms", "bbbp_bonds"),
        (task_tab2, "ESOL", "esol_atoms", "esol_bonds"),
    ]:
        with tab:
            atom_scores = result[atom_key]
            bond_scores = result[bond_key]
            st.image(draw_molecule(result["mol"], atom_scores, bond_scores), use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Top influential atoms**")
                st.dataframe(
                    [{"Atom index": i, "Element": result["mol"].GetAtomWithIdx(i).GetSymbol(), "Importance": round(score, 5)} for i, score, _ in atom_scores[:10]],
                    hide_index=True, use_container_width=True,
                )
            with c2:
                st.markdown("**Top influential bonds**")
                st.dataframe(
                    [{"Bond": f"{a}–{b}", "Type": str(result["mol"].GetBondBetweenAtoms(a,b).GetBondType()), "Importance": round(score, 5)} for a, b, score, _ in bond_scores[:10]],
                    hide_index=True, use_container_width=True,
                )

    import csv
    from io import StringIO
    report = StringIO()
    writer = csv.writer(report)
    writer.writerow(["GraphMind molecular analysis report"])
    writer.writerow(["Canonical SMILES", result["canonical"]])
    writer.writerow(["BBBP positive-class probability", result["bbbp_probability"]])
    writer.writerow(["ESOL predicted log solubility", result["esol_value"]])
    for key, value in result["descriptors"].items():
        writer.writerow([key, value])
    writer.writerow([])
    writer.writerow(["BBBP atom index", "Element", "Occlusion importance"])
    for idx, score, _ in result["bbbp_atoms"]:
        writer.writerow([idx, result["mol"].GetAtomWithIdx(idx).GetSymbol(), score])
    writer.writerow([])
    writer.writerow(["BBBP bond", "Bond type", "Occlusion importance"])
    for a, b, score, _ in result["bbbp_bonds"]:
        writer.writerow([f"{a}-{b}", str(result["mol"].GetBondBetweenAtoms(a,b).GetBondType()), score])
    st.download_button("Download analysis report (CSV)", report.getvalue(), file_name="graphmind_analysis.csv", mime="text/csv")

st.divider()
st.markdown("**Research disclaimer**  \nGraphMind is an educational and research prototype. Predictions are model outputs on benchmark tasks, not medical advice, laboratory measurements, validated pharmacokinetic properties, or recommendations for drug development.")
