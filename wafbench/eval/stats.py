"""Statistical rigor: stratified bootstrap 95% CIs and McNemar paired tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

from wafbench.eval.metrics import recall_at_fpr
from wafbench.types import CLASSES, BootstrapMetrics, ConfidenceInterval, McNemarResult


def _ci(point: float, samples: list[float], ci: float = 0.95) -> ConfidenceInterval:
    if not samples:
        return ConfidenceInterval(
            point=round(point, 6), ci_low=round(point, 6), ci_high=round(point, 6)
        )
    alpha = (1.0 - ci) * 0.5
    lo = float(np.quantile(samples, alpha))
    hi = float(np.quantile(samples, 1.0 - alpha))
    return ConfidenceInterval(
        point=round(point, 6),
        ci_low=round(min(lo, point), 6),
        ci_high=round(max(hi, point), 6),
    )


def _compute_metrics_fast(
    y_true: np.ndarray,
    probs: np.ndarray,
    risk: np.ndarray,
    y_bin: np.ndarray,
    threshold: float,
    num_classes: int,
) -> tuple[float, float, float, float]:
    pred_bin = (risk >= threshold).astype(np.int64)
    tp = int(np.sum((pred_bin == 1) & (y_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (y_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (y_bin == 1)))
    denom = 2 * tp + fp + fn
    bin_f1 = (2 * tp / denom) if denom > 0 else 0.0

    pred_multi = np.zeros_like(y_true)
    blk = pred_bin == 1
    if num_classes > 1 and np.any(blk):
        pred_multi[blk] = np.argmax(probs[blk, 1:], axis=1) + 1
    macro_f1 = float(
        f1_score(
            y_true,
            pred_multi,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    auc = float(roc_auc_score(y_bin, risk)) if np.unique(y_bin).size == 2 else 0.0
    r01 = recall_at_fpr(y_bin, risk, 0.001)
    return macro_f1, bin_f1, auc, r01


def bootstrap_confidence_intervals(
    y_true_ids: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    classes: tuple[str, ...] = CLASSES,
) -> BootstrapMetrics:
    """Compute stratified bootstrap 95% CIs for Macro-F1, F1, AUC, and R@0.1%."""
    y_true = np.asarray(y_true_ids, dtype=np.int64)
    probs = np.asarray(proba, dtype=np.float64)
    risk = 1.0 - probs[:, 0]
    y_bin = (y_true > 0).astype(np.int64)
    num_classes = len(classes)

    pt_macro, pt_bin, pt_auc, pt_r01 = _compute_metrics_fast(
        y_true, probs, risk, y_bin, threshold, num_classes
    )

    neg_idx = np.where(y_bin == 0)[0]
    pos_idx = np.where(y_bin == 1)[0]
    rng = np.random.default_rng(seed)

    macro_vals: list[float] = []
    bin_vals: list[float] = []
    auc_vals: list[float] = []
    r01_vals: list[float] = []

    for _ in range(max(10, n_bootstrap)):
        b_neg = rng.choice(neg_idx, size=neg_idx.size, replace=True) if neg_idx.size else neg_idx
        b_pos = rng.choice(pos_idx, size=pos_idx.size, replace=True) if pos_idx.size else pos_idx
        idx = np.concatenate([b_neg, b_pos])
        mf1, bf1, auc, r01 = _compute_metrics_fast(
            y_true[idx], probs[idx], risk[idx], y_bin[idx], threshold, num_classes
        )
        macro_vals.append(mf1)
        bin_vals.append(bf1)
        auc_vals.append(auc)
        r01_vals.append(r01)

    return BootstrapMetrics(
        n_bootstrap=max(10, n_bootstrap),
        macro_f1=_ci(pt_macro, macro_vals, ci=ci),
        binary_f1=_ci(pt_bin, bin_vals, ci=ci),
        roc_auc=_ci(pt_auc, auc_vals, ci=ci),
        recall_at_fpr_0_1=_ci(pt_r01, r01_vals, ci=ci),
    )


def mcnemar_test(
    y_true_bin: Sequence[int] | np.ndarray,
    pred_a_bin: Sequence[int] | np.ndarray,
    pred_b_bin: Sequence[int] | np.ndarray,
    *,
    model_a: str,
    model_b: str,
    level: str = "L0",
) -> McNemarResult:
    """Paired McNemar significance test using exact binomial p-value."""
    y = np.asarray(y_true_bin, dtype=np.int64)
    a_ok = np.asarray(pred_a_bin, dtype=np.int64) == y
    b_ok = np.asarray(pred_b_bin, dtype=np.int64) == y

    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    discordant = n01 + n10
    if discordant == 0:
        return McNemarResult(
            model_a=model_a,
            model_b=model_b,
            level=level,
            n01_a_wrong_b_right=0,
            n10_a_right_b_wrong=0,
            chi2=0.0,
            p_value=1.0,
            significant_at_0_05=False,
        )

    chi2 = float(((abs(n01 - n10) - 1.0) ** 2) / discordant) if abs(n01 - n10) > 1 else 0.0
    exact = binomtest(k=min(n01, n10), n=discordant, p=0.5, alternative="two-sided")
    p_val = float(exact.pvalue)
    return McNemarResult(
        model_a=model_a,
        model_b=model_b,
        level=level,
        n01_a_wrong_b_right=n01,
        n10_a_right_b_wrong=n10,
        chi2=round(chi2, 4),
        p_value=round(p_val, 8),
        significant_at_0_05=bool(p_val < 0.05),
    )
