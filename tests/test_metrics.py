import unittest

import numpy as np

from tidylang.metrics import compute_eer, compute_min_dcf, micro_macro_accuracy


class TestMetrics(unittest.TestCase):
    def test_eer_perfectly_separable(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        eer, _ = compute_eer(labels, scores)
        self.assertEqual(eer, 0.0)

    def test_eer_tied_scores(self):
        labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        scores = np.full(8, 0.5)
        eer, _ = compute_eer(labels, scores)
        self.assertAlmostEqual(eer, 0.5, places=6)

    def test_min_dcf_perfectly_separable(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        min_dcf, _ = compute_min_dcf(labels, scores, p_target=0.01)
        self.assertEqual(min_dcf, 0.0)

    def test_micro_macro_accuracy(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 1])  # one mistake: the second class-2 sample predicted as class 1
        micro, macro = micro_macro_accuracy(y_true, y_pred, num_classes=3)
        self.assertAlmostEqual(micro, 100.0 * 5 / 6)
        # class 2 has 1/2 correct (50%), classes 0 and 1 are 100%: macro = (100+100+50)/3
        self.assertAlmostEqual(macro, 250.0 / 3)

    def test_macro_accuracy_ignores_empty_classes_gracefully(self):
        # class index 2 never appears in y_true: confusion matrix row sum is 0.
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        micro, macro = micro_macro_accuracy(y_true, y_pred, num_classes=3)
        self.assertEqual(micro, 100.0)
        self.assertFalse(np.isnan(macro))


if __name__ == "__main__":
    unittest.main()
