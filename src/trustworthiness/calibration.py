"""Confidence calibration with temperature scaling.

Neural nets tend to be overconfident: a "92%" softmax is not actually right
92% of the time. Temperature scaling just divides the logits by a scalar T
(softmax(logits / T)) and picks T to minimise log loss on a held-out set.

T is fit on the VALIDATION set only, never the test set.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.utils.logger import get_logger

log = get_logger("trustskin.calib")


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE: bin confidences and look at the gap to accuracy. Lower is better."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            in_bin = (conf > lo) & (conf <= edges[-1])
        else:
            in_bin = (conf > lo) & (conf <= hi)
        if in_bin.sum() == 0:
            continue
        ece += (in_bin.sum() / len(conf)) * abs(acc[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


@torch.no_grad()
def collect_logits(model, loader, device="cpu"):
    """Run the model in eval mode and return (logits, labels)."""
    model.eval()
    model.to(device)
    all_logits, all_labels = [], []
    for images, labels, _ids in loader:
        logits = model(images.to(device))
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


class TemperatureScaler:
    def __init__(self, cfg, device="cpu"):
        cal = cfg.get("calibration", {})
        self.method = cal.get("method", "temperature_scaling")
        self.lr = float(cal.get("lr", 0.01))
        self.max_iter = int(cal.get("max_iter", 1000))
        self.device = device
        self.temperature = nn.Parameter(torch.ones(1, device=device))

    def tune_from_logits(self, logits, labels):
        """Fit T to minimise NLL on (validation) logits."""
        if self.method == "none":
            self.temperature.data.fill_(1.0)
            return float(self.temperature.item())

        logits_t = torch.from_numpy(logits).to(self.device)
        labels_t = torch.from_numpy(labels).long().to(self.device)

        optimizer = torch.optim.SGD([self.temperature], lr=self.lr)
        for _ in range(self.max_iter):
            optimizer.zero_grad()
            loss = F.cross_entropy(logits_t / self.temperature, labels_t)
            loss.backward()
            optimizer.step()
            if loss.item() < 1e-12:
                break

        log.info(f"Temperature fitted: T={float(self.temperature.item()):.4f} "
                 f"(NLL={float(loss.item()):.4f})")
        return float(self.temperature.item())

    def calibrate(self, logits):
        """Return calibrated probabilities: softmax(logits / T)."""
        logits_t = torch.from_numpy(logits).to(self.device)
        with torch.no_grad():
            probs = F.softmax(logits_t / self.temperature, dim=1)
        return probs.cpu().numpy()


def calibrate_model(model, val_loader, trust_cfg, device="cpu", save_dir=None):
    """Collect validation logits, fit T, and return (T, logits, labels)."""
    val_logits, val_labels = collect_logits(model, val_loader, device)

    uncal_probs = F.softmax(torch.from_numpy(val_logits), dim=1).numpy()
    log.info(f"ECE before calibration: {expected_calibration_error(uncal_probs, val_labels):.4f}")

    scaler = TemperatureScaler(trust_cfg, device=device)
    t = scaler.tune_from_logits(val_logits, val_labels)

    cal_probs = scaler.calibrate(val_logits)
    log.info(f"ECE after calibration:  {expected_calibration_error(cal_probs, val_labels):.4f}")

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "temperature.txt").write_text(f"{t:.6f}\n", encoding="utf-8")

    return t, val_logits, val_labels
