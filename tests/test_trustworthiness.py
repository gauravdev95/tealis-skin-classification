"""Trustworthiness unit tests — synthetic logits only, no dataset, no GPU.

Covers the three trust components named in the README:
  1. Calibration: expected calibration error (ECE) + temperature scaling.
  2. Uncertainty: Monte Carlo Dropout predictive entropy / mutual information.
  3. Trust Indicator: confidence/entropy thresholds + saliency gate.

Run:  python -m pytest tests/test_trustworthiness.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trustworthiness.calibration import (  # noqa: E402
    TemperatureScaler,
    expected_calibration_error,
)
from src.trustworthiness.trust_indicator import (  # noqa: E402
    TRUST_HIGH,
    TRUST_LOW,
    TRUST_REVIEW,
    TrustIndicator,
    trust_level,
)
from src.trustworthiness.uncertainty import (  # noqa: E402
    predictive_entropy,
    run_mc_dropout,
)

# Thresholds mirror configs/trust_config.yaml (high_conf 0.80, low_conf 0.50,
# high entropy 0.5, medium entropy 0.3, saliency gate off by default).
TRUST_CFG = {
    "trust_indicator": {
        "high_conf_threshold": 0.80,
        "low_conf_threshold": 0.50,
        "high_uncertainty_threshold": 0.5,
        "medium_uncertainty_threshold": 0.3,
        "explanation_saliency_frac": 0.0,
    }
}

rng = np.random.default_rng(42)


def _synthetic_logits(n=400, n_classes=7, confident=True):
    """Random logits + labels; `confident` scales logits up (overconfident)."""
    logits = rng.normal(0, 3.0 if confident else 1.0, size=(n, n_classes)).astype(np.float32)
    labels = rng.integers(0, n_classes, size=n)
    # Make the true class the argmax half the time (accuracy ~50%).
    half = np.arange(n)[: n // 2]
    logits[half, labels[half]] += 4.0
    return logits, labels


# --- 1. Calibration ---------------------------------------------------------

def test_ece_near_zero_for_calibrated_probs():
    # Hand-built calibrated probs: 90% of the 0.9-confidence bin is correct.
    probs = np.full((100, 2), [0.1, 0.9])
    labels = np.array([1] * 90 + [0] * 10)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert ece < 0.05


def test_ece_high_for_overconfident_probs():
    # 99% confident, right only half the time -> ECE must be large.
    probs = np.full((100, 2), [0.01, 0.99])
    labels = np.array([1] * 50 + [0] * 50)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert ece > 0.3


def test_temperature_scaling_reduces_ece():
    logits, labels = _synthetic_logits(confident=True)
    probs_raw = F.softmax(torch.from_numpy(logits), dim=1).numpy()
    ece_before = expected_calibration_error(probs_raw, labels)

    scaler = TemperatureScaler({"calibration": {"lr": 0.05, "max_iter": 500}})
    temperature = scaler.tune_from_logits(logits, labels)
    probs_cal = scaler.calibrate(logits)
    ece_after = expected_calibration_error(probs_cal, labels)

    assert temperature > 1.0  # overconfident logits need softening (T > 1)
    assert ece_after < ece_before
    assert np.allclose(probs_cal.sum(axis=1), 1.0, atol=1e-5)


# --- 2. Uncertainty (MC Dropout) ---------------------------------------------

class _TinyDropoutNet(nn.Module):
    def __init__(self, dropout_p=0.5):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.drop = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(16, 7)

    def forward(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))


def test_mc_dropout_disagreement_grows_with_dropout():
    torch.manual_seed(0)
    inputs = torch.randn(4, 8)
    out_high = run_mc_dropout(_TinyDropoutNet(dropout_p=0.5), inputs, n_forward_passes=30)
    out_none = run_mc_dropout(_TinyDropoutNet(dropout_p=0.0), inputs, n_forward_passes=30)

    # Dropout active -> draws disagree -> mutual information > 0.
    assert out_high["mutual_information"].mean() > 0.01
    # No dropout -> identical draws -> no epistemic uncertainty.
    assert out_none["mutual_information"].mean() < 1e-6
    assert out_high["predictive_entropy"].mean() >= out_none["predictive_entropy"].mean()
    assert out_high["mean_probs"].shape == (4, 7)
    assert out_high["n_passes"] == 30


def test_predictive_entropy_bounds():
    certain = np.array([[0.99, 0.005, 0.005]])
    uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert predictive_entropy(certain)[0] < 0.1
    assert predictive_entropy(uniform)[0] > 0.99


# --- 3. Trust Indicator ------------------------------------------------------

def test_trust_level_thresholds():
    assert trust_level(0.95, 0.10, TRUST_CFG) == TRUST_HIGH
    assert trust_level(0.65, 0.20, TRUST_CFG) == TRUST_REVIEW  # mid confidence
    assert trust_level(0.90, 0.40, TRUST_CFG) == TRUST_REVIEW  # medium entropy
    assert trust_level(0.30, 0.10, TRUST_CFG) == TRUST_LOW     # low confidence
    assert trust_level(0.90, 0.60, TRUST_CFG) == TRUST_LOW     # high entropy


def test_trust_level_saliency_gate_downgrades_high():
    cfg = {"trust_indicator": {**TRUST_CFG["trust_indicator"],
                               "explanation_saliency_frac": 0.5}}
    assert trust_level(0.95, 0.10, cfg, saliency_frac=0.2) == TRUST_REVIEW
    assert trust_level(0.95, 0.10, cfg, saliency_frac=0.8) == TRUST_HIGH


def test_trust_indicator_batch_counts():
    indicator = TrustIndicator(TRUST_CFG)
    result = indicator.evaluate(
        confidences=[0.95, 0.65, 0.30, 0.90],
        entropies=[0.10, 0.20, 0.10, 0.60],
    )
    assert result["levels"] == [TRUST_HIGH, TRUST_REVIEW, TRUST_LOW, TRUST_LOW]
    assert result["counts"] == {TRUST_HIGH: 1, TRUST_REVIEW: 1, TRUST_LOW: 2}
