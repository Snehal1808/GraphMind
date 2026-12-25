# GraphMind — Graph Neural Networks for Molecular Property Prediction

GraphMind explores molecular property prediction by representing molecules as graphs and learning from atom/bond connectivity with graph neural networks.

## Project roadmap

- **Phase 1 — Molecular data engineering:** BBBP and ESOL ingestion, RDKit featurization, PyTorch Geometric graph construction, Bemis–Murcko scaffold splits, and data validation.
- **Phase 2 — GCN baselines:** graph-level GCN models for BBBP classification and ESOL regression, validation-based checkpoint selection, held-out test metrics, and exportable checkpoints.
- **Phase 3 — Inference and Streamlit prototype:** SMILES input, molecular visualization, model-backed predictions, and clear model limitations.
- **Future research extensions:** GraphSAGE, GAT, GIN, edge-aware MPNN, multi-seed experiments, atom/substructure attribution, and comparative evaluation.

## Repository structure

```
configs/                 Experiment configurations
graphmind/models/        Reusable graph neural network models
graphmind/training/      Training and evaluation utilities
notebooks/               Google Colab notebooks
dashboard/               Streamlit prototype documentation
outputs/                 Local experiment artifacts (not committed)
```

## Run the notebooks

Run the Phase 1 notebook already present under `notebooks/` first. Then download and run the **GraphMind Phase 2 GCN Baselines** Colab notebook from the project conversation's provided download link. The Phase 2 notebook can clone this repository to obtain the model and training package.

Phase 2 expects Phase 1 processed graph split files:
`bbbp_{train,val,test}.pt` and `esol_{train,val,test}.pt`.

## Benchmarks

- **BBBP:** binary classification; report ROC-AUC, PR-AUC, F1, precision, recall, and accuracy.
- **ESOL:** regression; report MAE, RMSE, and R².

Checkpoint selection uses validation data; the held-out test split is evaluated after model selection. Results should always be interpreted alongside scaffold-split limitations and dataset size.

## Streamlit prototype

A separate inference-only Streamlit application is planned. It will accept SMILES strings, visualize molecules, load trained checkpoints, and present BBBP/ESOL estimates. Training and test-set evaluation controls will remain in the research notebooks, not the public app.

## Important limitations

GraphMind is an educational and research prototype. Predictions are computational estimates based on benchmark datasets and are not substitutes for experimental measurements, clinical judgement, or drug-development validation. No performance claims should be made until the notebooks have been run and their outputs reviewed.
