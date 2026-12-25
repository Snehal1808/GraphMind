# GraphMind Streamlit application

The public application is the repository-root `streamlit_app.py`.

## Deployment
1. Add `bbbp_gcn.pt` and `esol_mpnn.pt` from the Phase 9 deployment bundle to `models/`.
2. Deploy this repository to Streamlit Community Cloud.
3. Set the app entry point to `streamlit_app.py`.
4. The app runs inference on CPU and does not train or evaluate models.

The application mirrors the Phase 1 atom and bond featurization and checks the checkpoint dimensions at load time.
