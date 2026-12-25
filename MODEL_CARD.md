# GraphMind Model Card

## Intended use

GraphMind is an academic and portfolio demonstration of graph neural networks for molecular benchmark prediction. It provides:
- BBBP binary classification using a graph convolutional network (GCN).
- ESOL aqueous-solubility regression using an edge-aware message-passing neural network (MPNN).

It is intended for education, reproducibility, and exploration of molecular graph learning—not for clinical, therapeutic, regulatory, or compound-selection decisions.

## Model selection

| Task | Dataset | Selected model | Checkpoint source |
|---|---|---|---|
| Classification | BBBP | GCN | Phase 2 |
| Regression | ESOL | Edge-aware MPNN | Phase 6 |

Both models consume RDKit-derived molecular graphs using the Phase 1 feature schema: 128 atom features and 14 bond features. The GCN uses node features and graph connectivity; the MPNN uses node features and bond edge attributes.

## Reported benchmark performance

### Original fixed scaffold split

| Task | Metrics |
|---|---|
| BBBP GCN | ROC-AUC 0.8966; PR-AUC 0.9614; F1 0.9060; accuracy 85.24% |
| ESOL MPNN | MAE 0.5262; RMSE 0.7623; R² 0.8228 |

### Repeated-run robustness analysis

Phase 8 ran six experiments per task across three scaffold split seeds and two initialization seeds.

| Task | Metric | Mean ± standard deviation |
|---|---|---:|
| BBBP GCN | ROC-AUC | 0.8782 ± 0.0137 |
| BBBP GCN | PR-AUC | 0.9465 ± 0.0098 |
| ESOL MPNN | MAE | 0.7155 ± 0.0915 |
| ESOL MPNN | RMSE | 0.9631 ± 0.1205 |
| ESOL MPNN | R² | 0.7994 ± 0.0511 |

The fixed-split results and repeated-run summaries use different test partitions and protocols. Repeated test partitions can overlap; the reported standard deviations are descriptive stability summaries, not confidence intervals. Neither protocol establishes external-domain generalization.

## Inputs and outputs

**Input:** a valid molecular SMILES string.

**BBBP output:** positive-class model probability estimate for the BBBP benchmark label. It is not a measured permeability value and has not been demonstrated to be calibrated.

**ESOL output:** predicted log-solubility target (log mol/L). It is not an experimental measurement.

**Additional descriptors:** RDKit formula, molecular weight, cLogP, topological polar surface area, hydrogen-bond donors, and hydrogen-bond acceptors. These are computed descriptors, not GNN predictions.

## Explainability

The application reports atom and bond occlusion scores:
- An atom's feature vector is masked and the absolute change in raw model output is measured.
- Both directed graph edges representing a bond are removed and the absolute change in raw model output is measured.

These scores indicate sensitivity of the trained model to the specified perturbation. They are not causal attributions, chemically validated mechanisms, or proof of molecular activity.

## Limitations

- BBBP and ESOL are finite benchmark datasets and do not represent all molecules or chemical domains.
- Scaffold splitting reduces close structural overlap but does not substitute for external validation.
- BBBP probabilities have not been established as calibrated probabilities.
- Model outputs may be unreliable for out-of-distribution structures, unusual elements, unsupported chemistry, or molecules far from training examples.
- No prospective, experimental, clinical, pharmacological, or regulatory validation is claimed.
- The Streamlit app performs inference only; it does not retrain or update model weights.

## Responsible use

Do not use GraphMind predictions to diagnose, prescribe, select drug candidates, establish safety, or make clinical, regulatory, or investment decisions. Independent experimental validation and qualified domain review are necessary for any real-world scientific application.
