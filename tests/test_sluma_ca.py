"""Unit tests for SLUMA-CA Stage 2 calibration and statistical evaluation modules."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sluma import (
    PAPER_LOCKED_WEIGHTS,
    SLUMACARecalibrator,
    TASKS,
    decision_curve_net_benefit,
    exact_auroc,
    paired_bootstrap_delta_auroc,
    projected_npv,
    stratified_bootstrap_auroc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DUMMY_LOGITS = REPO_ROOT / "examples" / "dummy_sluma_ca_logits.json"


def test_paper_locked_weights_have_locked_thresholds_and_are_immutable():
    expected_thresholds = {
        "bmode_fibrosis": 0.427,
        "fatty": 0.806,
        "mash_all": 0.434,
    }
    for task, cut in expected_thresholds.items():
        assert PAPER_LOCKED_WEIGHTS[task].threshold == pytest.approx(cut)

    recal = SLUMACARecalibrator(params=PAPER_LOCKED_WEIGHTS)
    recal.params["bmode_fibrosis"].threshold = 0.999
    assert PAPER_LOCKED_WEIGHTS["bmode_fibrosis"].threshold == pytest.approx(0.427)


def test_fit_task_and_predict_proba_on_dummy_data():
    payload = json.loads(DUMMY_LOGITS.read_text(encoding="utf-8"))
    recal = SLUMACARecalibrator()
    for task in TASKS:
        rec = payload["valid"][task]
        fitted = recal.fit_task(
            task, rec["y"], rec["logit_img"], rec["logit_early"], rec["logit_clin"], rec["completeness"]
        )
        assert fitted.w_img >= 0.15 - 1e-9
        assert fitted.w_early >= 0.0
        assert fitted.w_clin >= 0.0
        assert fitted.w_conf >= 0.0
        probs = recal.predict_proba(
            task, rec["logit_img"], rec["logit_early"], rec["logit_clin"], rec["completeness"]
        )
        assert np.all((probs > 0.0) & (probs < 1.0))


def test_fit_task_rejects_invalid_inputs():
    recal = SLUMACARecalibrator()
    with pytest.raises(ValueError, match="equal lengths"):
        recal.fit_task("fatty", [0, 1], [0.1, 0.2], [0.1], [0.1, 0.2], [0.9, 0.9])
    with pytest.raises(ValueError, match="NaN"):
        recal.fit_task("fatty", [0, 1], [0.1, np.nan], [0.1, 0.2], [0.1, 0.2], [0.9, 0.9])
    with pytest.raises(ValueError, match="binary labels"):
        recal.fit_task("fatty", [0, 2], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.9, 0.9])
    with pytest.raises(ValueError, match="at least one positive"):
        recal.fit_task("fatty", [0, 0], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.9, 0.9])
    with pytest.raises(ValueError, match="completeness"):
        recal.fit_task("fatty", [0, 1], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [1.2, 0.9])


def test_bootstrap_metrics_dca_and_npv():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    sa = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    sb = np.array([0.4, 0.3, 0.6, 0.2, 0.5, 0.4, 0.7, 0.8])

    assert exact_auroc(y, sa) == pytest.approx(1.0)
    ci = stratified_bootstrap_auroc(y, sa, n_resamples=200, seed=0)
    assert ci["auroc"] == pytest.approx(1.0)
    assert ci["ci_low"] <= ci["auroc"] <= ci["ci_high"]

    cmp = paired_bootstrap_delta_auroc(y, sa, sb, n_resamples=200, seed=0)
    assert cmp["delta_auroc"] > 0.0
    assert 0.0 <= cmp["p_value"] <= 1.0

    dca = decision_curve_net_benefit(y, sa, [0.3, 0.5])
    assert dca["net_benefit"].shape == (2,)
    assert np.all(dca["net_benefit"] >= dca["treat_all"])

    npv = projected_npv(sensitivity=0.974, specificity=0.667, prevalences=[0.10, 0.30])
    assert npv[0] == pytest.approx(0.9957, abs=1e-3)
    assert npv[1] == pytest.approx(0.9836, abs=1e-3)


def test_cli_use_paper_weights_preserves_locked_thresholds():
    proc = subprocess.run(
        [sys.executable, "-m", "sluma.sluma_ca", "--input", str(DUMMY_LOGITS), "--use-paper-weights"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["parameters"]["bmode_fibrosis"]["threshold"] == pytest.approx(0.427)
    assert out["parameters"]["fatty"]["threshold"] == pytest.approx(0.806)
    assert out["parameters"]["mash_all"]["threshold"] == pytest.approx(0.434)
