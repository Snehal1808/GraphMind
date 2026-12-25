# GraphMind — Molecular Property Prediction with Graph Neural Networks

GraphMind is a research-oriented molecular machine-learning project. It represents molecules as graphs and investigates graph neural networks for molecular property prediction.

## Current progress

### Phase 1 — Molecular data engineering
- Downloads BBBP (binary classification) and ESOL (regression).
- Parses SMILES with RDKit and creates PyTorch Geometric graphs.
- Encodes atom and bond features.
- Creates Bemis–Murcko scaffold-based train/validation/test splits.
- Checks scaffold leakage and graph batching.

### Phase 2 — GCN baselines
- Implements a graph-level GCN with configurable depth, hidden size, dropout, and pooling.
- Trains BBBP classification and ESOL regression baselines.
- Selects checkpoints using validation performance.
- Exports checkpoints, metrics, and test predictions for downstream inference.

## Repository structure

```
GraphMind/
├── configs/
│   ├── phase1.yaml
│   └── phase2.json
├── dashboard/
├── graphmind/
│   ├── models/
│   │   └── gcn.py
│   └── training/
│       └── engine.py
├── notebooks/
│   ├── GraphMind_Phase1_Molecular_Data_Engineering.ipynb
│   └── GraphMind_Phase2_GCN_Baselines.ipynb
├── requirements.txt
└── README.md
```

## Run Phase 1
Open `notebooks/GraphMind_Phase1_Molecular_Data_Engineering.ipynb` in Google Colab and run all cells. The six graph split files are written to `/content/GraphMind/data/processed/`.

## Run Phase 2
1. Complete Phase 1 and retain the six processed files: `bbbp_{train,val,test}.pt` and `esol_{train,val,test}.pt`.
2. Open `notebooks/GraphMind_Phase2_GCN_Baselines.ipynb` in Google Colab.
3. Ensure the Phase 1 files are available under `/content/GraphMind/data/processed/`, or upload a ZIP containing them when prompted.
4. Run all cells. GPU is recommended; CPU is supported.
5. Download `GraphMind_Phase2_Artifacts.zip`.

## Evaluation
- BBBP: ROC-AUC, PR-AUC, F1, precision, recall, accuracy.
- ESOL: MAE, RMSE, R².

The test split is held out from checkpoint selection. Results should be reported with the scaffold split and not interpreted as experimental or clinical validation.

## Streamlit prototype
The planned Streamlit application will be inference-only: SMILES input, molecular visualization, saved-model predictions, and model limitations. Training and evaluation will remain in Colab/research workflows.

## Disclaimer
BBBP and ESOL predictions are benchmark-model estimates. They are not medical advice, drug-development decisions, or substitutes for laboratory measurements.


## Phase 3 — GraphSAGE comparison
- Adds a GraphSAGE graph-level model.
- Trains GCN and GraphSAGE on identical BBBP and ESOL scaffold splits.
- Uses validation-based checkpoint selection and evaluates the held-out test split after selection.
- Exports checkpoints, prediction arrays, per-run metrics, and a combined comparison CSV.

Open `notebooks/GraphMind_Phase3_GraphSAGE_Comparison.ipynb` in Google Colab. Upload the Phase 1 processed-data ZIP when prompted. The comparison is a single-seed baseline and should not be treated as proof of general superiority.


### Phase 4 — Graph Attention Networks (GAT)
- Implements multi-head GAT graph-level prediction for BBBP and ESOL.
- Uses the same scaffold splits and baseline training/evaluation pipeline.
- Exports GAT checkpoints, metrics, predictions, and a model comparison table.
- Notebook: `notebooks/GraphMind_Phase4_GAT.ipynb`.

### Phase 5 — Graph Isomorphism Network (GIN)
- Adds a GIN graph-level predictor using learnable MLP-based neighborhood aggregation.
- Trains GIN independently on BBBP classification and ESOL regression using the Phase 1 scaffold splits.
- Exports model checkpoints, validation-selected metrics, test predictions, and a compact results summary.
- Notebook: `notebooks/GraphMind_Phase5_GIN.ipynb`.

Open the Phase 5 notebook in Google Colab, upload the Phase 1 processed-data ZIP when prompted, run all cells, and download `GraphMind_Phase5_Artifacts.zip`. Phase 5 reports GIN results; combine them with the earlier phase artifacts for a complete architecture comparison. The current GIN implementation uses atom features and graph connectivity; bond-aware message passing is reserved for the later edge-aware MPNN phase.

### Phase 6 — Edge-aware Message Passing Neural Network (MPNN)
- Adds an edge-aware message-passing model that uses both atom features and bond features.
- Encodes bond features and combines source-node, destination-node, and bond representations to construct messages.
- Uses recurrent node updates and graph-level pooling for BBBP classification and ESOL regression.
- Exports checkpoints, metrics, test predictions, and a compact summary CSV.
- Notebook: `notebooks/GraphMind_Phase6_EdgeAware_MPNN.ipynb`.

Open the Phase 6 notebook in Google Colab, upload the Phase 1 processed-data ZIP when prompted, run all cells, and download `GraphMind_Phase6_Artifacts.zip`. The notebook checks that bond edge attributes are present and derives their feature dimension from the processed graphs.

### Phase 7 — Molecular Explainability
- Adds perturbation-based occlusion explanations for atom and bond importance.
- Measures the absolute change in the model's raw prediction after masking an atom feature vector or removing both directed entries of a bond.
- Provides an initial interpretation workflow using the selected BBBP GCN and ESOL edge-aware MPNN checkpoints.
- Notebook: `notebooks/GraphMind_Phase7_Molecular_Explainability.ipynb`.

Upload the Phase 1 processed-data ZIP, Phase 2 GCN artifacts ZIP, and Phase 6 MPNN artifacts ZIP when prompted. The notebook loads saved checkpoints without retraining and exports ranked atom/bond importance tables in the notebook output. Occlusion scores measure model sensitivity; they are not causal explanations or validated chemical mechanisms. Atom-to-SMILES visualization requires preserving or supplying the exact SMILES-to-graph atom ordering and is not inferred from graph indices alone.

### Phase 8 — Robustness and Generalization Analysis
- Repeats scaffold-based train/validation/test partitioning to examine sensitivity to molecular scaffold composition.
- Evaluates the selected BBBP GCN and ESOL edge-aware MPNN across three scaffold split seeds and two model initialization seeds (six runs per task).
- Keeps scaffold groups disjoint within each run and retries BBBP splits deterministically when a partition contains only one class.
- Selects checkpoints using validation ROC-AUC for BBBP and validation RMSE for ESOL; each run's test partition is evaluated only after checkpoint selection.
- Exports run-level metrics, scaffold-split audit information, and mean/standard-deviation stability summaries.
- Notebook: `notebooks/GraphMind_Phase8_Robustness_Generalization.ipynb`.
- Configuration: `configs/phase8.json`.

Open the Phase 8 notebook in Google Colab, upload the Phase 1 processed-data ZIP when prompted, and run all cells. It performs 12 training runs in total (six per dataset), so a GPU is recommended. This phase assesses stability of the selected models; it does not re-rank all five architectures. Repeated test partitions may overlap, so mean ± standard deviation are descriptive robustness summaries, not confidence intervals or external validation. Results remain benchmark estimates, not clinical or experimental validation.

### Phase 9 — Final Model Selection and Deployment Packaging
- Consolidates the established BBBP GCN checkpoint from Phase 2 and the edge-aware ESOL MPNN checkpoint from Phase 6.
- Strictly validates each checkpoint against its model class and saved architecture metadata without retraining.
- Exports a deployment bundle containing both checkpoints and a machine-readable manifest.
- Notebook: `notebooks/GraphMind_Phase9_Final_Model_Selection_Deployment.ipynb`.
- Configuration: `configs/phase9.json`.

Open the Phase 9 notebook in Google Colab and upload the Phase 2 GCN artifacts ZIP and Phase 6 MPNN artifacts ZIP. Run all cells and download `GraphMind_Phase9_Deployment_Bundle.zip`. Phase 8 evaluates repeated-run stability but does not produce one canonical champion checkpoint; Phase 9 therefore packages the established Phase 2/6 benchmark checkpoints. Before deployment, the inference app must reproduce Phase 1 atom/bond featurization exactly and pass a feature-dimension and prediction smoke test. The app is intended to be inference-only.

### Phase 10 — Streamlit Inference Application
- Adds a repository-root `streamlit_app.py` inference interface for BBBP classification and ESOL regression.
- Reproduces the Phase 1 RDKit atom and bond feature schema (128 atom features and 14 bond features) and validates checkpoint metadata before loading.
- Provides SMILES input, example molecules, 2D structure rendering, BBBP positive-class probability, ESOL log-solubility estimate, and occlusion-based atom/bond sensitivity views.
- Runs on CPU and performs inference only; it does not train or evaluate models.
- Streamlit theme: `.streamlit/config.toml`.

#### Deploy on Streamlit Community Cloud
1. Extract `GraphMind_Phase9_Deployment_Bundle.zip`.
2. Add `bbbp_gcn.pt` and `esol_mpnn.pt` to the repository's `models/` directory. See `models/README.md`.
3. Deploy the repository with entry point `streamlit_app.py`.
4. The app validates checkpoint task/dataset metadata and the Phase 1 feature dimensions at startup.

The two binary checkpoint files are not embedded in this source-code commit. The application will show a clear setup message until both files are added to `models/`. Explainability uses single-atom feature masking and undirected bond removal; importance scores measure model sensitivity and are not causal chemical explanations. Predictions are benchmark estimates, not laboratory or clinical measurements.
