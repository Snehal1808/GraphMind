# GraphMind — Phase 1: Molecular Data Engineering

GraphMind is a research-oriented Graph Neural Network project for molecular property prediction.

## Phase 1 scope
- Download MoleculeNet BBBP (classification) and ESOL (regression).
- Parse SMILES with RDKit.
- Convert molecules into PyTorch Geometric graph objects.
- Encode atom and bond features.
- Create Bemis–Murcko scaffold-based train/validation/test splits.
- Save processed graph objects and metadata.

## Run in Google Colab
1. Upload `notebooks/GraphMind_Phase1_Molecular_Data_Engineering.ipynb` to Colab.
2. Select a CPU or GPU runtime (Phase 1 does not require a GPU).
3. Run all cells.
4. Outputs are saved under `/content/GraphMind/data/processed/` and `/content/GraphMind/outputs/phase1/`.

## Datasets
- BBBP: MoleculeNet / DeepChem dataset.
- ESOL: Delaney aqueous solubility dataset.

## Validation
The notebook checks invalid SMILES, target validity, scaffold overlap between splits, graph tensor shapes, and PyG batch collation.

## Important
This phase prepares data only. No predictive performance is claimed. Drug-related predictions in later phases will be computational estimates, not experimentally validated conclusions.
