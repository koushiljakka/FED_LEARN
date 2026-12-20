import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler


class PrivateFedAvgSmokeTests(unittest.TestCase):
    def test_one_round_writes_accounted_model(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="dp-fedavg-test-") as temp:
            root = Path(temp)
            data, output = root / "data", root / "results_dp" / "grouped"
            data.mkdir()
            rng = np.random.default_rng(7)
            feature_names = [f"feature_{i}" for i in range(68)]
            for split, count in (("train", 64), ("val", 32), ("test", 32)):
                frame = pd.DataFrame(rng.normal(size=(count, 68)).astype("float32"),
                                     columns=feature_names)
                labels = np.zeros(count, dtype=np.int8)
                types = np.full(count, "BENIGN", dtype=object)
                if split != "train":
                    labels[-8:] = 1
                    types[-8:] = "SYNTHETIC_ATTACK"
                frame["is_attack"] = labels
                frame["attack_type"] = types
                frame.to_parquet(data / f"{split}.parquet", index=False)

            command = [sys.executable, str(project / "federated_dp.py"),
                       "--data-dir", str(data), "--out-dir", str(output),
                       "--partition", "iid", "--epsilon", "8", "--clients", "2",
                       "--rounds", "2", "--local-epochs", "1", "--batch-size", "8",
                       "--seed", "42", "--device", "cpu"]
            completed = subprocess.run(command, cwd=project, text=True,
                                       capture_output=True, timeout=180)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            run_dir = output / "iid" / "epsilon_8" / "seed_42"
            self.assertTrue((run_dir / "model.pt").is_file())
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertLessEqual(metrics["privacy"]["epsilon_spent_max_client"], 8.1)
            self.assertEqual(len(metrics["privacy"]["clients"]), 2)
            self.assertGreaterEqual(metrics["privacy"]["clients"][0]["accounted_steps"], 2)

            processed = root / "data" / "processed_grouped"
            processed.mkdir()
            joblib.dump({"features": feature_names,
                         "scaler": StandardScaler().fit(rng.normal(size=(20, 68)))},
                        processed / "preproc.joblib")
            input_csv = root / "new_flows.csv"
            sample = pd.DataFrame(rng.normal(size=(2, 68)), columns=feature_names)
            sample.loc[1, feature_names[0]] = np.nan
            sample.to_csv(input_csv, index=False)
            predictions = root / "predictions.csv"
            predict_command = [sys.executable, str(project / "predict.py"),
                               "--project-root", str(project), "--output-root", str(root),
                               "--input", str(input_csv), "--output", str(predictions),
                               "--experiment", "grouped", "--model", "dp-iid-e8"]
            predicted = subprocess.run(predict_command, cwd=project, text=True,
                                       capture_output=True, timeout=120)
            self.assertEqual(predicted.returncode, 0, predicted.stdout + predicted.stderr)
            scored = pd.read_csv(predictions)
            self.assertEqual(scored["prediction"].tolist()[1], "not_scored")
            self.assertIn(scored["prediction"].tolist()[0], {"suspicious", "likely_benign"})

            # Validation-only mode must work without a test split on disk.
            (data / "test.parquet").unlink()
            validation_command = [sys.executable, str(project / "federated_dp.py"),
                                  "--data-dir", str(data), "--out-dir", str(root / "validation_only"),
                                  "--partition", "iid", "--epsilon", "8", "--clients", "2",
                                  "--rounds", "2", "--local-epochs", "1", "--batch-size", "8",
                                  "--seed", "42", "--device", "cpu", "--max-grad-norm", "0.7",
                                  "--validation-only"]
            validation_run = subprocess.run(validation_command, cwd=project, text=True,
                                            capture_output=True, timeout=180)
            self.assertEqual(validation_run.returncode, 0,
                             validation_run.stdout + validation_run.stderr)
            validation_metrics = json.loads(
                (root / "validation_only/iid/epsilon_8/seed_42/metrics.json").read_text(encoding="utf-8"))
            self.assertIn("validation_tuning", validation_metrics)
            self.assertNotIn("pr_auc", validation_metrics)
            self.assertEqual(validation_metrics["run"]["max_grad_norm"], 0.7)


if __name__ == "__main__":
    unittest.main()
