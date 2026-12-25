# GraphMind model checkpoints

Place the two checkpoint files from `GraphMind_Phase9_Deployment_Bundle.zip` in this directory:

- `bbbp_gcn.pt`
- `esol_mpnn.pt`

Do not rename or modify the files. The Streamlit application validates their metadata and the Phase 1 atom/bond feature dimensions at startup. The checkpoint files are intentionally not committed by the notebook; add them to this folder through GitHub or another supported deployment artifact workflow.
