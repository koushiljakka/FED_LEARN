"""Local Streamlit interface for scoring CIC-IDS2017 flow CSV files."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import json
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Private Flow Anomaly Demo", page_icon="🛡️", layout="wide")
st.title("Flow Anomaly Detection Demo")
st.caption("Scores CIC-IDS2017-style flow rows with a model trained by this project.")
st.info("Files are processed locally on this computer. Scores are anomaly scores, not attack probabilities.")

project_root = Path(st.sidebar.text_input(
    "Project folder", str(Path(__file__).resolve().parent))).expanduser().resolve()
artifact_root = Path(st.sidebar.text_input(
    "Data and model output folder", str(project_root))).expanduser().resolve()
experiment = st.sidebar.selectbox("Saved experiment", ["grouped", "capture"])
if experiment == "grouped":
    models = ["centralized", "fedavg-iid", "fedavg-feature-skew"]
    dp_base = artifact_root / "results_dp/grouped"
    for partition in ("iid", "feature-skew"):
        for epsilon in (1, 3, 8):
            if (dp_base / partition / f"epsilon_{epsilon}" / "seed_42/model.pt").is_file():
                models.append(f"dp-{partition}-e{epsilon}")
    if (dp_base / "privacy_analysis.json").is_file():
        selection = json.loads((dp_base / "privacy_analysis.json").read_text(encoding="utf-8"))
        if selection.get("protocol", {}).get("selected_model"):
            models.append("dp-selected")
else:
    models = ["centralized", "fedavg-iid", "fedavg-feature-skew"]
model_name = st.sidebar.selectbox("Model", models)
if model_name.startswith("dp-"):
    if model_name == "dp-selected":
        selected_report = json.loads((dp_base / "privacy_analysis.json").read_text(encoding="utf-8"))
        checkpoint = Path(selected_report["protocol"]["selected_model"]["checkpoint"])
        dp_metrics_path = checkpoint.parent / "metrics.json"
    else:
        model_spec = model_name[len("dp-"):]
        partition_name, epsilon_name = model_spec.rsplit("-e", 1)
        dp_metrics_path = (dp_base / partition_name / f"epsilon_{float(epsilon_name):g}"
                           / "seed_42" / "metrics.json")
    secure_rng = False
    if dp_metrics_path.is_file():
        dp_metrics = json.loads(dp_metrics_path.read_text(encoding="utf-8"))
        secure_rng = bool(dp_metrics.get("privacy", {}).get("cryptographic_rng_enabled", False))
    if not secure_rng:
        st.warning("This DP-SGD checkpoint did not use Opacus secure mode. Treat its privacy accounting as exploratory, not as a final cryptographically secure guarantee.")
    st.warning("The reported DP budget covers DP-SGD model training on fixed preprocessed inputs. Data-dependent cleaning, feature selection, scaler fitting, and release of preprocessing artifacts are not included, so this is not an end-to-end privacy guarantee.")
if model_name.startswith("dp-feature-skew-"):
    st.warning("This feature-skew run is a partitioning diagnostic. Client routing depends on flow values, so its record-level accounting has an additional limitation compared with IID runs.")
threshold_options = ["p95", "f1"]
if experiment == "grouped" and (artifact_root / "results_dp/grouped/privacy_analysis.json").is_file():
    threshold_options.append("validation-budget")
threshold_name = st.sidebar.selectbox("Alert threshold", threshold_options)

uploaded = st.file_uploader("Choose a flow CSV", type=["csv"])
if uploaded is not None:
    st.write(f"Input: **{uploaded.name}** · {uploaded.size:,} bytes")
    if st.button("Score flows", type="primary"):
        with tempfile.TemporaryDirectory(prefix="flow-anomaly-") as temp_name:
            temp_dir = Path(temp_name)
            input_path = temp_dir / Path(uploaded.name).name
            output_path = temp_dir / "flow_predictions.csv"
            input_path.write_bytes(uploaded.getvalue())
            command = [sys.executable, str(project_root / "predict.py"),
                       "--project-root", str(project_root), "--output-root", str(artifact_root),
                       "--input", str(input_path),
                       "--output", str(output_path), "--experiment", experiment,
                       "--model", model_name, "--threshold", threshold_name]
            result = subprocess.run(command, cwd=project_root, capture_output=True,
                                    text=True, check=False)
            if result.returncode != 0:
                st.error("Could not score this file. Check that it contains the 68 required numeric flow features and that the selected model exists.")
                with st.expander("Details"):
                    st.code(result.stderr or result.stdout)
            else:
                scored = pd.read_csv(output_path, low_memory=False)
                suspicious = int((scored["prediction"] == "suspicious").sum())
                not_scored = int((scored["prediction"] == "not_scored").sum())
                col1, col2, col3 = st.columns(3)
                col1.metric("Rows", f"{len(scored):,}")
                col2.metric("Flagged suspicious", f"{suspicious:,}")
                col3.metric("Not scored", f"{not_scored:,}")
                st.dataframe(scored.head(100), use_container_width=True)
                st.download_button("Download predictions CSV", output_path.read_bytes(),
                                   file_name=f"{Path(uploaded.name).stem}_predictions.csv",
                                   mime="text/csv")
                label_column = next((col for col in scored.columns
                                     if str(col).strip().casefold() == "label"), None)
                if label_column:
                    st.subheader("Evaluation against the included labels")
                    valid = scored["prediction"] != "not_scored"
                    actual = scored.loc[valid, label_column].astype(str).str.strip().str.casefold() != "benign"
                    predicted = scored.loc[valid, "prediction"] == "suspicious"
                    benign = ~actual
                    attacks = actual
                    tp = int((actual & predicted).sum())
                    fp = int((benign & predicted).sum())
                    fn = int((attacks & ~predicted).sum())
                    precision = tp / max(tp + fp, 1)
                    recall = tp / max(tp + fn, 1)
                    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
                    a, b, c, d = st.columns(4)
                    a.metric("Precision", f"{precision:.3f}")
                    b.metric("Attack recall", f"{recall:.3f}")
                    c.metric("F1", f"{f1:.3f}")
                    d.metric("Benign false-alarm rate", f"{fp / max(int(benign.sum()), 1):.3f}")
                with st.expander("Run details"):
                    st.code(result.stdout)
else:
    st.write("Upload a CSV with the same 68 CIC-IDS2017 flow feature columns used in training.")
