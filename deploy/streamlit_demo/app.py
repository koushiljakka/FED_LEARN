"""Standalone Streamlit Cloud demo for Federated Network Anomaly Detection."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from model_utils import EXPERIMENTS, MODELS, load_bundle, score_csv_bytes


APP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"

st.set_page_config(
    page_title="Federated Flow Anomaly Demo",
    page_icon="🛡️",
    layout="wide",
)
st.title("Federated Network Anomaly Detection Demo")
st.caption(
    "CIC-IDS2017 benign-only autoencoder prototype — Centralized vs. FedAvg "
    "(IID & feature-skew)."
)
st.info(
    "Scores are MSE reconstruction errors, not calibrated attack probabilities. "
    "This is an academic prototype (single-PC simulation; no secure aggregation; "
    "cross-day Friday FPR is ~12%)."
)


@st.cache_resource(show_spinner="Loading model and scaler...")
def get_bundle(experiment: str, model_name: str):
    return load_bundle(ARTIFACTS_DIR, experiment, model_name)


experiment = st.sidebar.selectbox(
    "Experiment split",
    list(EXPERIMENTS.keys()),
    help="grouped = feature-group-disjoint random split; capture = Mon-Wed train / Thu val / Fri test.",
)
model_name = st.sidebar.selectbox("Model", list(MODELS.keys()))
threshold_name = st.sidebar.selectbox(
    "Alert threshold",
    ["p95", "f1"],
    help="p95 = benign validation 95th percentile (default); f1 = optimistic label-tuned validation threshold.",
)

try:
    model, scaler, feature_names, metrics = get_bundle(experiment, model_name)
    threshold = float(metrics[threshold_name]["threshold"])
except FileNotFoundError as exc:
    st.error(str(exc))
    st.markdown(
        "Run `powershell -ExecutionPolicy Bypass -File .\\copy_artifacts.ps1` "
        "from `deploy/streamlit_demo/` to copy the small saved model files (~400 KB)."
    )
    st.stop()

with st.sidebar.expander("Saved test metrics (reference)", expanded=True):
    st.write(f"**Threshold ({threshold_name}):** `{threshold:.6g}`")
    st.write(f"**PR-AUC:** `{metrics.get('pr_auc', 0):.4f}`")
    st.write(f"**ROC-AUC:** `{metrics.get('roc_auc', 0):.4f}`")
    t_stats = metrics.get(threshold_name, {})
    st.write(f"**F1:** `{t_stats.get('f1', 0):.4f}`")
    st.write(f"**Recall:** `{t_stats.get('recall', 0):.4f}`")
    st.write(f"**FPR:** `{t_stats.get('fpr', 0):.4f}`")

uploaded = st.file_uploader("Upload a CIC-IDS2017 flow CSV (68 required numeric features)", type=["csv"])
if uploaded is None:
    st.write(
        "Upload a CSV containing the same 68 numeric flow feature columns used in training. "
        "An optional `Label` column is supported for evaluation."
    )
    with st.expander("View required feature columns (68)"):
        st.write(", ".join(feature_names))
    st.stop()

st.write(f"Input: **{uploaded.name}** · {uploaded.size:,} bytes")
if st.button("Score flows", type="primary"):
    try:
        with st.spinner("Scoring rows..."):
            scored = score_csv_bytes(
                uploaded.getvalue(), model, scaler, feature_names, threshold
            )
    except Exception as exc:
        st.error(f"Could not score this file: {exc}")
        st.stop()

    suspicious = int((scored["prediction"] == "suspicious").sum())
    not_scored = int((scored["prediction"] == "not_scored").sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(scored):,}")
    col2.metric("Flagged suspicious", f"{suspicious:,}")
    col3.metric("Likely benign", f"{len(scored) - suspicious - not_scored:,}")
    col4.metric("Not scored", f"{not_scored:,}")

    st.dataframe(scored.head(100), use_container_width=True)
    st.download_button(
        "Download predictions CSV",
        scored.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(uploaded.name).stem}_{experiment}_{model_name}_predictions.csv",
        mime="text/csv",
    )

    label_column = next(
        (col for col in scored.columns if str(col).strip().casefold() == "label"),
        None,
    )
    if label_column:
        st.subheader("Evaluation against included labels")
        valid = scored["prediction"] != "not_scored"
        actual = scored.loc[valid, label_column].astype(str).str.strip().str.casefold() != "benign"
        predicted = scored.loc[valid, "prediction"] == "suspicious"
        benign = ~actual
        tp = int((actual & predicted).sum())
        fp = int((benign & predicted).sum())
        fn = int((actual & ~predicted).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        fpr = fp / max(int(benign.sum()), 1)
        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{precision:.3f}")
        b.metric("Attack recall", f"{recall:.3f}")
        c.metric("F1", f"{f1:.3f}")
        d.metric("Benign FPR", f"{fpr:.3f}")
