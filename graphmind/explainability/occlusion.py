from copy import deepcopy
import torch
from torch_geometric.data import Data, Batch

@torch.no_grad()
def occlusion_explanations(model, graph, task="regression", max_atoms=None):
    """Return perturbation-based atom and bond importance for one molecular graph.

    Importance is the absolute change in the raw model output after masking an
    atom feature vector or removing a bond (both directed edge entries).
    This is a model-sensitivity explanation, not a causal or chemical proof.
    """
    model.eval()
    device = next(model.parameters()).device
    g = deepcopy(graph).cpu()
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    base = float(model(Batch.from_data_list([g]).to(device)).reshape(-1)[0].cpu())

    atom_scores = []
    atom_indices = range(g.num_nodes)
    if max_atoms is not None:
        atom_indices = list(atom_indices)[:max_atoms]
    for idx in atom_indices:
        masked = deepcopy(g)
        masked.x[idx] = 0
        pred = float(model(Batch.from_data_list([masked]).to(device)).reshape(-1)[0].cpu())
        atom_scores.append({"atom_index": int(idx), "score": abs(pred-base), "masked_prediction": pred})

    bond_scores = []
    if getattr(g, "edge_attr", None) is not None:
        pairs = {}
        for edge_idx, (src, dst) in enumerate(g.edge_index.t().tolist()):
            key = (min(src, dst), max(src, dst))
            pairs.setdefault(key, []).append(edge_idx)
        for (a,b), edge_ids in pairs.items():
            # Remove both directions so an undirected chemical bond is perturbed once.
            keep = torch.ones(g.edge_index.size(1), dtype=torch.bool)
            keep[edge_ids] = False
            masked = deepcopy(g)
            masked.edge_index = masked.edge_index[:, keep]
            masked.edge_attr = masked.edge_attr[keep]
            pred = float(model(Batch.from_data_list([masked]).to(device)).reshape(-1)[0].cpu())
            bond_scores.append({"atom_i": int(a), "atom_j": int(b), "score": abs(pred-base), "masked_prediction": pred})
    atom_scores.sort(key=lambda x: x["score"], reverse=True)
    bond_scores.sort(key=lambda x: x["score"], reverse=True)
    return {"baseline_raw_prediction": base, "atom_importance": atom_scores, "bond_importance": bond_scores,
            "method": "single-feature/bond occlusion; absolute raw-output change"}
