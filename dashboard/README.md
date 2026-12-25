# GraphMind Streamlit prototype (planned)

The Streamlit application will be inference-only:
- Accept and validate a SMILES string.
- Render the molecular structure using RDKit.
- Convert the molecule into the exact Phase 1 graph representation.
- Load the trained BBBP and ESOL GCN checkpoints.
- Display estimated BBB penetration classification probability and ESOL log-solubility estimate.
- Show atom-level graph context / explanation in a later phase.
- Clearly communicate that outputs are model estimates, not medical or experimental conclusions.

Phase 3 will add production-consistent featurization, model loading, a reusable prediction API, and the Streamlit app.
