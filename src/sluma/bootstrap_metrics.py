"""General statistical evaluation utilities for SLUMA-CA.

Provides NumPy-only implementations of the discrimination, paired bootstrap,
decision-curve, and Bayes-projected NPV metrics used in:
    "System One Foundation Model for Multimodal Ultrasound Liver Understanding"
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def _validate_binary_and_scores(
    y_true: Sequence[int] | np.ndarray,
    *score_arrays: Sequence[float] | np.ndarray,
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    y_raw = np.asarray(y_true, dtype=np.float64)
    if y_raw.ndim != 1 or y_raw.size == 0 or not np.all(np.isfinite(y_raw)):
        raise ValueError("y_true must be a non-empty 1D array of finite binary labels.")
    unique_vals = set(np.unique(y_raw).tolist())
    if not unique_vals.issubset({0.0, 1.0}):
        raise ValueError(f"y_true must contain only binary labels {{0, 1}}, got {sorted(unique_vals)}.")
    y = y_raw.astype(np.int64)
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        raise ValueError("y_true must contain at least one positive and one negative sample.")

    checked = []
    for idx, arr in enumerate(score_arrays):
        s = np.asarray(arr, dtype=np.float64)
        if s.ndim != 1 or s.shape[0] != y.shape[0]:
            raise ValueError(
                f"score array {idx} must be a 1D array of length {y.shape[0]}, got shape {s.shape}."
            )
        if not np.all(np.isfinite(s)):
            raise ValueError(f"score array {idx} contains NaN or infinite values.")
        checked.append(s)
    return y, tuple(checked)


def exact_auroc(y_true: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Exact Wilcoxon-Mann-Whitney AUROC handling ties."""
    y, (s,) = _validate_binary_and_scores(y_true, scores)
    pos = s[y == 1]
    neg = s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def stratified_bootstrap_auroc(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Class-stratified bootstrap confidence interval for AUROC."""
    y, (s,) = _validate_binary_and_scores(y_true, scores)
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10.")

    pos = s[y == 1]
    neg = s[y == 0]
    point = exact_auroc(y, s)
    rng = np.random.default_rng(seed)

    # Precompute pairwise comparison matrix M[i, j] in {0, 0.5, 1}
    diff = pos[:, None] - neg[None, :]
    comp = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)

    n_pos, n_neg = len(pos), len(neg)
    wp = rng.multinomial(n_pos, np.full(n_pos, 1.0 / n_pos), size=n_resamples).astype(np.float64)
    wn = rng.multinomial(n_neg, np.full(n_neg, 1.0 / n_neg), size=n_resamples).astype(np.float64)
    boots = np.einsum("bi,ij,bj->b", wp, comp, wn) / (n_pos * n_neg)

    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return {"auroc": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap_delta_auroc(
    y_true: Sequence[int] | np.ndarray,
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired class-stratified bootstrap comparison of AUROC(A) - AUROC(B)."""
    y, (sa, sb) = _validate_binary_and_scores(y_true, scores_a, scores_b)
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10.")

    pos_a, neg_a = sa[y == 1], sa[y == 0]
    pos_b, neg_b = sb[y == 1], sb[y == 0]
    auc_a = exact_auroc(y, sa)
    auc_b = exact_auroc(y, sb)
    delta = auc_a - auc_b

    diff_a = pos_a[:, None] - neg_a[None, :]
    comp_a = (diff_a > 0).astype(np.float64) + 0.5 * (diff_a == 0).astype(np.float64)
    diff_b = pos_b[:, None] - neg_b[None, :]
    comp_b = (diff_b > 0).astype(np.float64) + 0.5 * (diff_b == 0).astype(np.float64)

    n_pos, n_neg = len(pos_a), len(neg_a)
    rng = np.random.default_rng(seed)
    wp = rng.multinomial(n_pos, np.full(n_pos, 1.0 / n_pos), size=n_resamples).astype(np.float64)
    wn = rng.multinomial(n_neg, np.full(n_neg, 1.0 / n_neg), size=n_resamples).astype(np.float64)

    boots_a = np.einsum("bi,ij,bj->b", wp, comp_a, wn) / (n_pos * n_neg)
    boots_b = np.einsum("bi,ij,bj->b", wp, comp_b, wn) / (n_pos * n_neg)
    deltas = boots_a - boots_b

    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(deltas, [alpha, 1.0 - alpha])
    p_two_sided = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "auroc_a": float(auc_a),
        "auroc_b": float(auc_b),
        "delta_auroc": float(delta),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(1.0, p_two_sided),
    }


def decision_curve_net_benefit(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute decision-curve net benefit and harm-to-benefit-weighted net reduction per 100 patients."""
    y, (p,) = _validate_binary_and_scores(y_true, probs)
    ths = np.asarray(thresholds, dtype=np.float64)
    if ths.ndim != 1 or ths.size == 0 or np.any((ths <= 0.0) | (ths >= 1.0)):
        raise ValueError("thresholds must be a non-empty 1D array strictly inside (0, 1).")

    n = float(y.shape[0])
    prevalence = float(np.mean(y == 1))
    odds = ths / (1.0 - ths)
    nb_all = prevalence - (1.0 - prevalence) * odds

    nb_model = np.empty_like(ths)
    for i, pt in enumerate(ths):
        pred = p >= pt
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        nb_model[i] = tp / n - (fp / n) * odds[i]

    net_reduction_per_100 = (nb_model - nb_all) / odds * 100.0
    return {
        "thresholds": ths,
        "net_benefit": nb_model,
        "treat_all": nb_all,
        "treat_none": np.zeros_like(ths),
        "net_reduction_per_100": net_reduction_per_100,
    }


def projected_npv(
    sensitivity: float,
    specificity: float,
    prevalences: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute Bayes-projected negative predictive value across disease prevalences."""
    if not (0.0 <= sensitivity <= 1.0 and 0.0 <= specificity <= 1.0):
        raise ValueError("sensitivity and specificity must lie in [0, 1].")
    pi = np.asarray(prevalences, dtype=np.float64)
    if pi.ndim != 1 or pi.size == 0 or np.any((pi < 0.0) | (pi > 1.0)):
        raise ValueError("prevalences must be a non-empty 1D array inside [0, 1].")
    num = specificity * (1.0 - pi)
    den = num + (1.0 - sensitivity) * pi
    return np.where(den > 0.0, num / den, np.nan)
