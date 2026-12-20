import unittest

import numpy as np

from privacy_analysis import evaluate_threshold, threshold_at_fpr


class ThresholdSelectionTests(unittest.TestCase):
    def test_threshold_respects_validation_false_alarm_budget(self):
        scores = np.array([0.0, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0])
        labels = np.array([0, 0, 0, 0, 0, 1, 1, 1])
        names = np.array(["BENIGN"] * 5 + ["A", "B", "B"])
        threshold, observed_fpr = threshold_at_fpr(scores, labels, names, 0.2)
        self.assertLessEqual(observed_fpr, 0.2)
        self.assertGreaterEqual(threshold, 0.79)

    def test_test_metrics_report_macro_attack_recall(self):
        labels = np.array([0, 0, 1, 1, 1])
        names = np.array(["BENIGN", "BENIGN", "A", "A", "B"])
        metrics = evaluate_threshold(np.array([0.1, 0.8, 0.7, 0.2, 0.9]),
                                     labels, names, 0.5)
        self.assertAlmostEqual(metrics["fpr"], 0.5)
        self.assertAlmostEqual(metrics["per_attack_recall"]["A"], 0.5)
        self.assertAlmostEqual(metrics["per_attack_recall"]["B"], 1.0)
        self.assertAlmostEqual(metrics["macro_attack_recall"], 0.75)


if __name__ == "__main__":
    unittest.main()
