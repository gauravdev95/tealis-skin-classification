"""Trust indicator: combine confidence, uncertainty and explanation.

Given a calibrated confidence and an uncertainty value, pick one of three
levels:

    HIGH TRUST      - high confidence and low uncertainty
    REVIEW NEEDED   - mid confidence or medium uncertainty
    LOW TRUST       - low confidence or high uncertainty

Thresholds live in trust_config.yaml.
"""

import numpy as np

TRUST_HIGH = "HIGH TRUST"
TRUST_REVIEW = "REVIEW NEEDED"
TRUST_LOW = "LOW TRUST"


def trust_level(confidence, entropy, trust_cfg, saliency_frac=None):
    """Classify a single prediction into a trust level."""
    ind = trust_cfg.get("trust_indicator", trust_cfg)
    hi_conf = float(ind.get("high_conf_threshold", 0.80))
    lo_conf = float(ind.get("low_conf_threshold", 0.50))
    hi_ent = float(ind.get("high_uncertainty_threshold", 0.5))
    med_ent = float(ind.get("medium_uncertainty_threshold", 0.3))
    sal_gate = float(ind.get("explanation_saliency_frac", 0.0))

    # LOW beats REVIEW beats HIGH.
    if confidence < lo_conf or entropy >= hi_ent:
        level = TRUST_LOW
    elif confidence < hi_conf or entropy > med_ent:
        level = TRUST_REVIEW
    else:
        level = TRUST_HIGH

    # If the explanation barely covers the lesion, don't fully trust it.
    if (saliency_frac is not None and sal_gate > 0
            and saliency_frac < sal_gate and level == TRUST_HIGH):
        level = TRUST_REVIEW

    return level


class TrustIndicator:
    def __init__(self, trust_cfg):
        self.cfg = trust_cfg

    def evaluate(self, confidences, entropies, saliency_fracs=None):
        """Evaluate trust for a batch. Returns levels plus a count breakdown."""
        confidences = np.asarray(confidences)
        entropies = np.asarray(entropies)

        levels = []
        for i in range(len(confidences)):
            frac = float(saliency_fracs[i]) if saliency_fracs is not None else None
            levels.append(trust_level(float(confidences[i]), float(entropies[i]),
                                      self.cfg, frac))

        return {
            "levels": levels,
            "counts": {
                TRUST_HIGH: levels.count(TRUST_HIGH),
                TRUST_REVIEW: levels.count(TRUST_REVIEW),
                TRUST_LOW: levels.count(TRUST_LOW),
            },
        }
