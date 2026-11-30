"""Scoring metrics shared by Task 1 (identification) and Task 2 (verification).

All functions operate on plain numpy arrays so they can be reused both for
offline evaluation (with ground-truth labels) and for sanity checks during
training.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def micro_macro_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    """Micro (overall) and macro (per-class averaged) accuracy for closed-set
    identification (Task 1).

    Macro accuracy averages the per-class recall, so classes with few
    examples weigh as much as frequent ones -- this is the metric used by
    the TidyLang challenge leaderboard alongside micro accuracy.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    micro = 100.0 * (y_true == y_pred).mean() if len(y_true) else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    with np.errstate(invalid="ignore", divide="ignore"):
        per_class_recall = np.diag(cm) / cm.sum(axis=1)
    per_class_recall = np.nan_to_num(per_class_recall, nan=0.0)
    macro = 100.0 * per_class_recall.mean()

    return float(micro), float(macro)


def compute_det_curve(y_true: np.ndarray, y_score: np.ndarray):
    """False-positive / false-negative rates at every achievable threshold.

    O(n log n) implementation: sort scores once, then sweep the threshold
    from +inf down to -inf while maintaining running false-accept /
    false-reject counts.

    Returns:
        fpr, fnr, thresholds -- same length, fpr[0] == 0, fnr[0] == 1
        (threshold = +inf, i.e. everything rejected).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    order = np.argsort(-y_score)
    y_sorted = y_true[order]

    n_target = np.sum(y_true == 1)
    n_nontarget = np.sum(y_true == 0)

    # Cumulative counts of targets/non-targets accepted as threshold decreases.
    target_hits = np.cumsum(y_sorted == 1)
    nontarget_hits = np.cumsum(y_sorted == 0)

    fnr = np.concatenate(([n_target], n_target - target_hits)) / max(n_target, 1)
    fpr = np.concatenate(([0], nontarget_hits)) / max(n_nontarget, 1)
    thresholds = np.concatenate(([np.inf], y_score[order]))

    return fpr, fnr, thresholds


def compute_eer(y_true: np.ndarray, y_score: np.ndarray):
    """Equal Error Rate: threshold where false-accept and false-reject rates
    cross. Returns (eer, threshold), eer in [0, 1].
    """
    fpr, fnr, thresholds = compute_det_curve(y_true, y_score)
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return float(eer), float(thresholds[idx])


def compute_min_dcf(y_true: np.ndarray, y_score: np.ndarray,
                     p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0):
    """Minimum (normalized) Detection Cost Function, as used for the
    TidyLang Task 2 leaderboard (p_target = 0.01).
    """
    fpr, fnr, thresholds = compute_det_curve(y_true, y_score)
    dcf = c_miss * p_target * fnr + c_fa * (1 - p_target) * fpr
    dcf_norm = dcf / min(c_miss * p_target, c_fa * (1 - p_target))
    idx = np.nanargmin(dcf_norm)
    return float(dcf_norm[idx]), float(thresholds[idx])
