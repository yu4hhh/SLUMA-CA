"""Reference implementation of SLUMA-CA Stage 2 conflict-aware calibration.

Implements the task-specific conflict-aware calibration equation described in:
    "System One Foundation Model for Multimodal Ultrasound Liver Understanding"

For each clinical endpoint t in {bmode_fibrosis, fatty, mash_all}:

    logit_final = w_img * logit_img
                + w_early * logit_early
                + w_clin * r * logit_clin
                + w_conf * r * |p_early - p_img| * (logit_img - logit_early)
                + b

where:
    - logit_img      : Image-only ultrasound anchor logit
    - logit_early    : Early cross-modal VLM logit (multiview ultrasound + clinical text)
    - logit_clin     : Completeness-normalized masked clinical branch logit
    - r in [0, 1]    : Fraction of observed variables among the 18 routine clinical variables
    - p_img, p_early : sigmoid(logit_img), sigmoid(logit_early)

Parameters (w_img >= 0.15, w_early >= 0, w_clin >= 0, w_conf >= 0, b) and Youden
operating thresholds are fitted strictly on the validation split via a pairwise
ranking loss + binary cross-entropy + L2 objective, then locked prior to testing.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import minimize as _scipy_minimize
except ImportError:  # pragma: no cover - optional fallback when scipy is absent
    _scipy_minimize = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


TASKS: Tuple[str, ...] = ("bmode_fibrosis", "fatty", "mash_all")

CLINICAL_FEATURES: Tuple[str, ...] = (
    "Age", "Sex", "BMI", "WC", "DM", "HBV",
    "AST", "ALT", "GGT", "PLT", "ALB", "ALP",
    "DB", "Insulin", "PT", "HDL", "pSWE_Vs", "pSWE_E",
)


@dataclass
class TaskCalibrationParams:
    """Task-specific SLUMA-CA Stage 2 calibration parameters and locked operating threshold."""

    w_img: float
    w_early: float
    w_clin: float
    w_conf: float
    bias: float
    threshold: float = 0.5


# Validation-locked Stage 2 weights and Youden operating thresholds reported in the manuscript (valid, n=79).
PAPER_LOCKED_WEIGHTS: Dict[str, TaskCalibrationParams] = {
    "bmode_fibrosis": TaskCalibrationParams(
        w_img=0.1500, w_early=0.5221, w_clin=0.6714, w_conf=0.0505, bias=0.2205, threshold=0.427
    ),
    "fatty": TaskCalibrationParams(
        w_img=0.2972, w_early=0.3368, w_clin=0.5075, w_conf=0.1148, bias=0.2795, threshold=0.806
    ),
    "mash_all": TaskCalibrationParams(
        w_img=0.1500, w_early=0.4612, w_clin=0.2602, w_conf=0.0000, bias=-0.0494, threshold=0.434
    ),
}


def _validate_branch_arrays(
    logit_img: Sequence[float] | np.ndarray,
    logit_early: Sequence[float] | np.ndarray,
    logit_clin: Sequence[float] | np.ndarray,
    completeness: Sequence[float] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l_img = np.asarray(logit_img, dtype=np.float64)
    l_early = np.asarray(logit_early, dtype=np.float64)
    l_clin = np.asarray(logit_clin, dtype=np.float64)
    r = np.asarray(completeness, dtype=np.float64)

    for name, arr in (
        ("logit_img", l_img),
        ("logit_early", l_early),
        ("logit_clin", l_clin),
        ("completeness", r),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
        if arr.size == 0:
            raise ValueError(f"{name} must not be empty.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinite values.")

    lengths = {l_img.shape[0], l_early.shape[0], l_clin.shape[0], r.shape[0]}
    if len(lengths) != 1:
        raise ValueError(
            "Input arrays must have equal lengths; got "
            f"logit_img={l_img.shape[0]}, logit_early={l_early.shape[0]}, "
            f"logit_clin={l_clin.shape[0]}, completeness={r.shape[0]}."
        )
    if np.any((r < 0.0) | (r > 1.0)):
        raise ValueError("completeness values must lie within [0, 1].")
    return l_img, l_early, l_clin, r


def _validate_binary_labels(y_true: Sequence[int] | np.ndarray, expected_len: int) -> np.ndarray:
    y_raw = np.asarray(y_true, dtype=np.float64)
    if y_raw.ndim != 1 or y_raw.shape[0] != expected_len:
        raise ValueError(
            f"y_true must be a 1D array of length {expected_len}, got shape {y_raw.shape}."
        )
    if not np.all(np.isfinite(y_raw)):
        raise ValueError("y_true contains NaN or infinite values.")
    unique_vals = set(np.unique(y_raw).tolist())
    if not unique_vals.issubset({0.0, 1.0}):
        raise ValueError(f"y_true must contain only binary labels {{0, 1}}, got {sorted(unique_vals)}.")
    y = y_raw.astype(np.int64)
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        raise ValueError("y_true must contain at least one positive (1) and one negative (0) sample.")
    return y


def compute_auroc(y_true: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Exact Wilcoxon-Mann-Whitney AUROC handling ties."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.all(np.isfinite(s)):
        raise ValueError("scores must be a non-empty 1D array of finite values.")
    y = _validate_binary_labels(y_true, s.shape[0])
    pos = s[y == 1]
    neg = s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def select_youden_threshold(y_true: Sequence[int] | np.ndarray, probs: Sequence[float] | np.ndarray) -> float:
    """Select operating threshold maximizing Youden's J (sensitivity + specificity - 1)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("probs must be a non-empty 1D array of finite values.")
    y = _validate_binary_labels(y_true, p.shape[0])
    pos_total = int(np.sum(y == 1))
    neg_total = int(np.sum(y == 0))
    candidates = sorted(set(p.tolist()) | {math.nextafter(float(np.max(p)), math.inf)})
    best_cut = 0.5
    best_j = -2.0
    for cut in candidates:
        sens = np.sum((y == 1) & (p >= cut)) / pos_total
        spec = np.sum((y == 0) & (p < cut)) / neg_total
        j = float(sens + spec - 1.0)
        if j > best_j or (math.isclose(j, best_j, abs_tol=1e-12) and cut > best_cut):
            best_j = j
            best_cut = float(cut)
    return best_cut


def _pairwise_auc_surrogate(logits: np.ndarray, y: np.ndarray) -> float:
    pos = logits[y == 1]
    neg = logits[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(np.logaddexp(0.0, -diff)))


def _binary_cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def sluma_ca_logits(
    logit_img: Sequence[float] | np.ndarray,
    logit_early: Sequence[float] | np.ndarray,
    logit_clin: Sequence[float] | np.ndarray,
    completeness: Sequence[float] | np.ndarray,
    params: TaskCalibrationParams,
) -> np.ndarray:
    """Apply SLUMA-CA conflict-aware Stage 2 calibration."""
    l_img, l_early, l_clin, r = _validate_branch_arrays(logit_img, logit_early, logit_clin, completeness)

    p_img = _sigmoid(l_img)
    p_early = _sigmoid(l_early)
    conflict = np.abs(p_early - p_img) * (l_img - l_early)

    return (
        params.w_img * l_img
        + params.w_early * l_early
        + params.w_clin * r * l_clin
        + params.w_conf * r * conflict
        + params.bias
    )


class SLUMACARecalibrator:
    """Validation-only fitter and inference engine for SLUMA-CA Stage 2 calibration."""

    def __init__(
        self,
        anchor_floor: float = 0.15,
        bce_weight: float = 0.25,
        l2_weight: float = 0.05,
        params: Mapping[str, TaskCalibrationParams] | None = None,
    ) -> None:
        self.anchor_floor = anchor_floor
        self.bce_weight = bce_weight
        self.l2_weight = l2_weight
        # Deep-copy TaskCalibrationParams instances to avoid mutating caller/global constants.
        self.params: Dict[str, TaskCalibrationParams] = (
            {task: replace(p) for task, p in params.items()} if params else {}
        )

    def fit_task(
        self,
        task: str,
        y_true: Sequence[int] | np.ndarray,
        logit_img: Sequence[float] | np.ndarray,
        logit_early: Sequence[float] | np.ndarray,
        logit_clin: Sequence[float] | np.ndarray,
        completeness: Sequence[float] | np.ndarray,
    ) -> TaskCalibrationParams:
        """Fit task parameters strictly on the validation set with non-negative constraints."""
        l_img, l_early, l_clin, r = _validate_branch_arrays(logit_img, logit_early, logit_clin, completeness)
        y = _validate_binary_labels(y_true, l_img.shape[0])

        def objective(theta: np.ndarray) -> float:
            candidate = TaskCalibrationParams(
                w_img=float(theta[0]),
                w_early=float(theta[1]),
                w_clin=float(theta[2]),
                w_conf=float(theta[3]),
                bias=float(theta[4]),
            )
            logits = sluma_ca_logits(l_img, l_early, l_clin, r, candidate)
            auc_loss = _pairwise_auc_surrogate(logits, y)
            bce_loss = _binary_cross_entropy(logits, y)
            reg = self.l2_weight * float(np.sum(theta[:4] ** 2))
            return auc_loss + self.bce_weight * bce_loss + reg

        x0 = np.array([max(0.25, self.anchor_floor), 0.40, 0.30, 0.05, 0.0], dtype=np.float64)
        bounds = [
            (self.anchor_floor, None),  # visual anchor floor w_img >= 0.15
            (0.0, None),                # w_early >= 0
            (0.0, None),                # w_clin >= 0
            (0.0, None),                # w_conf >= 0
            (None, None),               # unconstrained bias b_t
        ]
        if _scipy_minimize is not None:
            result = _scipy_minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
            theta_opt = result.x
        else:
            theta_opt = x0.copy()
            lr = 0.05
            eps = 1e-5
            lower = np.array([self.anchor_floor, 0.0, 0.0, 0.0, -np.inf], dtype=np.float64)
            for _ in range(400):
                grad = np.zeros_like(theta_opt)
                for i in range(len(theta_opt)):
                    step = np.zeros_like(theta_opt)
                    step[i] = eps
                    grad[i] = (objective(theta_opt + step) - objective(theta_opt - step)) / (2.0 * eps)
                theta_opt = np.maximum(theta_opt - lr * grad, lower)
        fitted = TaskCalibrationParams(
            w_img=float(theta_opt[0]),
            w_early=float(theta_opt[1]),
            w_clin=float(theta_opt[2]),
            w_conf=float(theta_opt[3]),
            bias=float(theta_opt[4]),
        )
        probs = _sigmoid(sluma_ca_logits(l_img, l_early, l_clin, r, fitted))
        fitted.threshold = select_youden_threshold(y, probs)
        self.params[task] = fitted
        return fitted

    def predict_proba(
        self,
        task: str,
        logit_img: Sequence[float] | np.ndarray,
        logit_early: Sequence[float] | np.ndarray,
        logit_clin: Sequence[float] | np.ndarray,
        completeness: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        if task not in self.params:
            raise KeyError(f"Task '{task}' has not been fitted or loaded.")
        logits = sluma_ca_logits(logit_img, logit_early, logit_clin, completeness, self.params[task])
        return _sigmoid(logits)

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        return {task: asdict(p) for task, p in self.params.items()}


def _evaluate_split(
    recalibrator: SLUMACARecalibrator,
    split_records: Mapping[str, Mapping[str, Sequence[float]]],
    tasks: Iterable[str],
) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    aurocs = []
    for task in tasks:
        if task not in split_records:
            continue
        rec = split_records[task]
        y = np.asarray(rec["y"], dtype=np.int64)
        probs = recalibrator.predict_proba(
            task, rec["logit_img"], rec["logit_early"], rec["logit_clin"], rec["completeness"]
        )
        auc = compute_auroc(y, probs)
        cut = recalibrator.params[task].threshold
        acc = float(np.mean((probs >= cut) == (y == 1)))
        aurocs.append(auc)
        report[task] = {"auroc": round(auc, 4), "accuracy": round(acc, 4), "threshold": round(cut, 4)}
    if aurocs:
        report["macro_auroc"] = round(float(np.mean(aurocs)), 4)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit or apply SLUMA-CA conflict-aware Stage 2 calibration."
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON file with split/task branch logits")
    parser.add_argument(
        "--use-paper-weights",
        action="store_true",
        help="Use manuscript validation-locked weights and locked operating thresholds without refitting",
    )
    parser.add_argument("--anchor-floor", type=float, default=0.15, help="Lower bound for w_img (default: 0.15)")
    parser.add_argument("--bce-weight", type=float, default=0.25, help="Binary cross-entropy weight in objective")
    parser.add_argument("--l2-weight", type=float, default=0.05, help="L2 regularization strength")
    parser.add_argument("--output", type=Path, help="Optional JSON path to save parameters and metrics")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if args.use_paper_weights:
        recal = SLUMACARecalibrator(params=PAPER_LOCKED_WEIGHTS)
    else:
        if "valid" not in payload:
            raise ValueError("Input JSON must contain a 'valid' split when fitting parameters.")
        recal = SLUMACARecalibrator(
            anchor_floor=args.anchor_floor, bce_weight=args.bce_weight, l2_weight=args.l2_weight
        )
        for task in TASKS:
            if task in payload["valid"]:
                rec = payload["valid"][task]
                recal.fit_task(
                    task, rec["y"], rec["logit_img"], rec["logit_early"], rec["logit_clin"], rec["completeness"]
                )

    summary = {
        "parameters": recal.to_dict(),
        "metrics": {
            split: _evaluate_split(recal, split_data, TASKS)
            for split, split_data in payload.items()
            if isinstance(split_data, dict)
        },
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
