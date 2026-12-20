# Streamlit Community Cloud Demo Bundle

Self-contained web demo for **Federated Network Anomaly Detection (CIC-IDS2017)**.
Contains **no** raw datasets, parquet files, or Opacus dependency — only the
lightweight inference code and ~400 KB of saved model/scaler artifacts.

## 1. Copy the small model artifacts (leaves original files untouched)

From PowerShell inside `deploy/streamlit_demo`:

```powershell
powershell -ExecutionPolicy Bypass -File .\copy_artifacts.ps1
```

## 2. Test locally

```powershell
& ..\..\fl-env\Scripts\python.exe -m streamlit run .\app.py
```

## 3. Deploy to Streamlit Community Cloud (free public URL)

1. Create a new GitHub repo and push **only** the contents of `deploy/streamlit_demo/` (including the `artifacts/` folder created in step 1).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repo, branch `main`, and main file path `app.py`, then click **Deploy**.

### Important Demo Limits
- Academic prototype only — single-PC FedAvg simulation without secure aggregation.
- Scores are MSE reconstruction errors, not attack probabilities.
- Friday capture-day holdout shows ~12% benign FPR at the Thursday `p95` threshold.
- No DP model is included because none met the internal `0.6255` validation target.
