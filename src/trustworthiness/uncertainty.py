"""Uncertainty estimation with Monte Carlo Dropout.

If a trained model has dropout, we can sample from it at inference by keeping
the network in train mode (so dropout stays on). Running the same image N
times gives N softmax draws. Agreement means the model is certain,
disagreement means it is not.

We report predictive entropy (normalised: 0 = certain, 1 = max uncertainty).
"""

import numpy as np
import torch
import torch.nn.functional as F


def predictive_entropy(probs):
    """Shannon entropy per sample, normalised to [0, 1]."""
    probs = np.clip(probs, 1e-12, 1.0)
    H = -np.sum(probs * np.log(probs), axis=1)
    return H / np.log(probs.shape[1])


@torch.no_grad()
def run_mc_dropout(model, inputs, n_forward_passes=50, temperature=1.0,
                   device="cpu"):
    """Sample the model N times (dropout on) and aggregate."""
    model.to(device)
    model.train()          # keep dropout active for sampling

    inputs = inputs.to(device)
    all_probs = []
    for _ in range(n_forward_passes):
        logits = model(inputs) / temperature
        all_probs.append(F.softmax(logits, dim=1))

    stacked = torch.stack(all_probs, dim=0)      # (T, B, C)
    mean_probs = stacked.mean(dim=0)             # (B, C)

    probs_np = mean_probs.cpu().numpy()
    # Expected entropy = mean over passes of each draw's entropy.
    per_draw_H = -torch.sum(stacked * torch.log(stacked.clamp_min(1e-12)), dim=-1)
    expected_entropy = per_draw_H.mean(dim=0).cpu().numpy() / np.log(stacked.size(-1))
    # Predictive entropy of the averaged distribution.
    H = predictive_entropy(probs_np)
    # Mutual info = predictive entropy - expected entropy (epistemic part).
    mi = np.clip(H - expected_entropy, 0.0, None)

    model.eval()          # back to deterministic mode
    return {
        "mean_probs": probs_np,
        "predictive_entropy": H,
        "expected_entropy": expected_entropy,
        "mutual_information": mi,
        "n_passes": n_forward_passes,
    }


def classify_by_uncertainty(entropy, trust_cfg):
    """Map normalised entropy onto 'low'/'medium'/'high'. Thresholds from config."""
    ind = trust_cfg.get("trust_indicator", {})
    high_t = float(ind.get("high_uncertainty_threshold", 0.5))
    med_t = float(ind.get("medium_uncertainty_threshold", 0.3))

    levels = np.where(
        entropy >= high_t, "high",
        np.where(entropy > med_t, "medium", "low"),
    )
    return levels
