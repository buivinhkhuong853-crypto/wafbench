"""Classification, low-FPR operating point, and robustness metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from wafbench.types import CLASSES, LevelMetrics


def recall_at_fpr(y_binary: np.ndarray, risk_scores: np.ndarray, target_fpr: float) -> float:
    """Compute highest achievable TPR (recall) where FPR <= ``target_fpr``."""
    y_bin = np.asarray(y_binary, dtype=np.int64)
    scores = np.asarray(risk_scores, dtype=np.float64)
    if y_bin.size == 0 or np.all(y_bin == 0) or np.all(y_bin == 1):
        return 0.0
    fpr, tpr, _ = roc_curve(y_bin, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if valid.size == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def compute_robustness_drop(f1_l0: float, f1_l3: float) -> float:
    """Return F1 degradation delta from clean (L0) to heavy obfuscation (L3)."""
    return round(float(f1_l0 - f1_l3), 6)


def _downsample_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    max_points: int = 200,
) -> tuple[list[float], list[float]]:
    if fpr.size <= max_points:
        return [round(float(x), 6) for x in fpr], [round(float(y), 6) for y in tpr]
    # Preserve dense sampling in low-FPR regime plus uniform coverage across [0, 1].
    low_mask = fpr <= 0.05
    low_indices = np.where(low_mask)[0]
    if low_indices.size > max_points // 2:
        low_pick = np.linspace(0, low_indices.size - 1, max_points // 2, dtype=int)
        low_idx = low_indices[low_pick]
    else:
        low_idx = low_indices
    rest_idx = np.linspace(0, fpr.size - 1, max_points // 2, dtype=int)
    merged = np.unique(np.concatenate([low_idx, rest_idx]))
    return [round(float(fpr[i]), 6) for i in merged], [round(float(tpr[i]), 6) for i in merged]


def compute_classification_metrics(
    y_true_ids: np.ndarray | list[int],
    proba: np.ndarray,
    *,
    level: int = 0,
    threshold: float = 0.5,
    classes: tuple[str, ...] = CLASSES,
) -> LevelMetrics:
    """Compute binary, low-FPR, and multi-class metrics for a prediction matrix."""
    y_true = np.asarray(y_true_ids, dtype=np.int64)
    probs = np.asarray(proba, dtype=np.float64)
    num_classes = len(classes)

    risk_scores = 1.0 - probs[:, 0]
    y_bin_true = (y_true > 0).astype(np.int64)
    y_bin_pred = (risk_scores >= threshold).astype(np.int64)

    bin_prec, bin_rec, bin_f1, _ = precision_recall_fscore_support(
        y_bin_true,
        y_bin_pred,
        average="binary",
        zero_division=0,
    )

    if np.unique(y_bin_true).size == 2:
        auc = float(roc_auc_score(y_bin_true, risk_scores))
        fpr, tpr, _ = roc_curve(y_bin_true, risk_scores)
        fpr_list, tpr_list = _downsample_curve(fpr, tpr)
    else:
        auc = 0.0
        fpr_list, tpr_list = [0.0, 1.0], [0.0, 1.0]

    rec_0_1 = recall_at_fpr(y_bin_true, risk_scores, target_fpr=0.001)
    rec_1_0 = recall_at_fpr(y_bin_true, risk_scores, target_fpr=0.01)

    y_multi_pred = np.zeros_like(y_true)
    block_mask = y_bin_pred == 1
    if num_classes > 1 and np.any(block_mask):
        y_multi_pred[block_mask] = np.argmax(probs[block_mask, 1:], axis=1) + 1

    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_multi_pred,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    per_cls = f1_score(
        y_true,
        y_multi_pred,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    per_class_f1 = {classes[i]: round(float(per_cls[i]), 6) for i in range(num_classes)}
    cm = confusion_matrix(y_true, y_multi_pred, labels=list(range(num_classes)))

    return LevelMetrics(
        level=level,
        num_samples=int(y_true.size),
        precision=round(float(bin_prec), 6),
        recall=round(float(bin_rec), 6),
        f1=round(float(bin_f1), 6),
        macro_precision=round(float(macro_prec), 6),
        macro_recall=round(float(macro_rec), 6),
        macro_f1=round(float(macro_f1), 6),
        roc_auc=round(auc, 6),
        recall_at_fpr_0_1=round(rec_0_1, 6),
        recall_at_fpr_1_0=round(rec_1_0, 6),
        per_class_f1=per_class_f1,
        confusion_matrix=[[int(v) for v in row] for row in cm.tolist()],
        fpr_curve=fpr_list,
        tpr_curve=tpr_list,
    )
