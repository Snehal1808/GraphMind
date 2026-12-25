# GraphMind — Molecular Property Prediction with Graph Neural Networks

**GraphMind** is an end-to-end molecular machine-learning project that converts SMILES strings into molecular graphs and applies graph neural networks (GNNs) to two benchmark prediction tasks:

- **BBBP:** binary classification of blood–brain barrier penetration.
- **ESOL:** regression for aqueous solubility.

The project covers molecular data engineering, architecture comparisons, edge-aware message passing, perturbation-based explainability, repeated-split robustness analysis, checkpoint packaging, and a public inference-only Streamlit application.

**Live application:** https://graphmind18.streamlit.app  
**Repository:** https://github.com/Snehal1808/GraphMind

> GraphMind is an educational and research prototype. Predictions are benchmark-model estimates, not laboratory measurements, clinical conclusions, or recommendations for therapeutic or compound-selection decisions.

---

## Live application

The Streamlit application accepts a SMILES string and provides:

- RDKit-based 2D molecular structure rendering.
- BBBP positive-class probability from a trained GCN.
- ESOL predicted log-solubility from an edge-aware MPNN.
- Computed molecular descriptors: formula, molecular weight, cLogP, TPSA, hydrogen-bond donors and acceptors.
- Atom and bond occlusion-sensitivity visualizations.
- Ranked atom/bond importance tables and downloadable CSV analysis report.
- Benchmark metrics and robustness context.

The app runs inference on CPU. It does not train, fine-tune, or evaluate models.

## Selected model results

### Original fixed scaffold-split benchmark

| Dataset | Selected architecture | Test metrics |
|---|---|---|
| BBBP | GCN | ROC-AUC **0.8966**, PR-AUC **0.9614**, F1 **0.9060**, accuracy **85.24%** |
| ESOL | Edge-aware MPNN | MAE **0.5262**, RMSE **0.7623**, R² **0.8228** |

### Phase 8 — repeated-run robustness

Six runs per task, using three scaffold split seeds and two model initialization seeds.

| Dataset | Metric | Mean ± standard deviation |
|---|---|---:|
| BBBP · GCN | ROC-AUC | 0.8782 ± 0.0137 |
| BBBP · GCN | PR-AUC | 0.9465 ± 0.0098 |
| ESOL · MPNN | MAE | 0.7155 ± 0.0915 |
| ESOL · MPNN | RMSE | 0.9631 ± 0.1205 |
| ESOL · MPNN | R² | 0.7994 ± 0.0511 |

The fixed-split metrics and Phase 8 summaries come from different evaluation protocols and should not be compared as if they were the same test set. Repeated test partitions may overlap; mean ± standard deviation are descriptive stability summaries, not confidence intervals or external validation. Performance on these benchmark datasets does not guarantee performance on arbitrary molecules.

## Architecture comparison

Five graph architectures were benchmarked on BBBP and ESOL using the Phase 1 scaffold splits.

| Architecture | BBBP ROC-AUC | ESOL MAE | ESOL RMSE | ESOL R² |
|---|---:|---:|---:|---:|
| GCN | **0.8966** | 0.9497 | 1.2727 | 0.5062 |
| GraphSAGE | 0.8745 | 0.8370 | 1.1089 | 0.6251 |
| GAT | 0.8685 | 0.7348 | 0.9467 | 0.7268 |
| GIN | 0.8662 | 0.5990 | 0.8036 | 0.8031 |
| Edge-aware MPNN | 0.8505 | **0.5262** | **0.7623** | **0.8228** |

These are single-seed, fixed-split benchmark comparisons. The selected models were GCN for BBBP and edge-aware MPNN for ESOL based on their respective task metrics.

## Model card

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, model selection, benchmark evaluation, explainability scope, limitations, and responsible-use guidance.

## Methodology

### Molecular graph representation
- Molecules are parsed from SMILES using RDKit.
- Atoms become graph nodes; chemical bonds become edges.
- Atom feature dimension: **128**.
- Bond feature dimension: **14**.
- Dataset partitions use Bemis–Murcko scaffold grouping to reduce structural leakage across train, validation and test sets.

### Models
- **GCN:** graph convolution baseline.
- **GraphSAGE:** neighborhood aggregation.
- **GAT:** multi-head graph attention.
- **GIN:** learnable MLP-based neighborhood aggregation.
- **Edge-aware MPNN:** incorporates atom and bond features in message construction and recurrent node updates.

The GCN, GraphSAGE, GAT and GIN implementations use atom features and graph connectivity. The MPNN explicitly incorporates bond features.

### Explainability
Atom and bond importance are estimated through occlusion:
- Atom features are masked and the absolute change in raw model output is measured.
- Both directed entries of a chemical bond are removed and the absolute output change is measured.

These scores indicate model sensitivity to perturbations. They are not causal explanations, validated mechanisms, or evidence that an atom or bond determines a molecular property.

---

## Development phases

| Phase | Scope | Status |
|---|---|---|
| 1 | Molecular data engineering and scaffold splits | Complete |
| 2 | GCN baselines | Complete |
| 3 | GraphSAGE comparison | Complete |
| 4 | Graph Attention Networks | Complete |
| 5 | Graph Isomorphism Network | Complete |
| 6 | Edge-aware MPNN | Complete |
| 7 | Molecular explainability | Complete |
| 8 | Robustness and generalization analysis | Complete |
| 9 | Final model selection and deployment packaging | Complete |
| 10 | Streamlit inference application | Deployed |

### Reproducible notebooks

- [Phase 1 — Molecular Data Engineering](notebooks/GraphMind_Phase1_Molecular_Data_Engineering.ipynb)
- [Phase 2 — GCN Baselines](notebooks/GraphMind_Phase2_GCN_Baselines.ipynb)
- [Phase 3 — GraphSAGE](notebooks/GraphMind_Phase3_GraphSAGE_Comparison.ipynb)
- [Phase 4 — GAT](notebooks/GraphMind_Phase4_GAT.ipynb)
- [Phase 5 — GIN](notebooks/GraphMind_Phase5_GIN.ipynb)
- [Phase 6 — Edge-aware MPNN](notebooks/GraphMind_Phase6_EdgeAware_MPNN.ipynb)
- [Phase 7 — Molecular Explainability](notebooks/GraphMind_Phase7_Molecular_Explainability.ipynb)
- [Phase 8 — Robustness and Generalization](notebooks/GraphMind_Phase8_Robustness_Generalization.ipynb)
- [Phase 9 — Final Model Selection and Deployment](notebooks/GraphMind_Phase9_Final_Model_Selection_Deployment.ipynb)

Open notebooks in Google Colab from GitHub. Data and artifact ZIPs are generated by the respective notebook workflows; follow each notebook's upload/download instructions.

## Run locally

Use Python 3.11 for the pinned deployment environment.

```bash
git clone https://github.com/Snehal1808/GraphMind.git
cd GraphMind
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Place the Phase 9 checkpoint files in `models/`:

- `models/bbbp_gcn.pt`
- `models/esol_mpnn.pt`

See [models/README.md](models/README.md). The application checks checkpoint task metadata and feature dimensions before inference.

## Deployment

The live app is deployed on Streamlit Community Cloud from the `main` branch with `streamlit_app.py` as its entry point.

Deployment configuration:
- `runtime.txt`: Python 3.11.
- `requirements.txt`: pinned PyTorch/PyG/RDKit/NumPy/PyArrow dependencies.
- `packages.txt`: Linux system libraries used by RDKit drawing.
- `.streamlit/config.toml`: app theme.

## Technology stack

Python · PyTorch · PyTorch Geometric · RDKit · NumPy · Streamlit · scikit-learn · Google Colab

## Limitations and responsible use

- BBBP and ESOL are benchmark datasets; they do not cover all chemical space.
- Scaffold splits provide a more structure-aware evaluation than random splits, but do not replace external validation.
- The BBBP output is a model probability estimate and has not been established as a calibrated probability.
- ESOL output is a predicted log-solubility target, not an experimental measurement.
- Occlusion importance is perturbation sensitivity, not causality.
- No clinical, pharmacological, or laboratory validation is claimed.
- Do not use the application to make medical, therapeutic, regulatory, or drug-development decisions.

## Acknowledgements

Built as an academic portfolio project to study graph representation learning and molecular property prediction using publicly available benchmark datasets.
