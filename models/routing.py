"""Fuse logits within each active route and average calibrated probabilities across routes."""
import numpy as np
from scipy.special import expit


def affine(logit, fit):
    return expit(fit["slope"] * logit + fit["intercept"])


def mixed_logit(global_logit, experts, region, weight, mask):
    g = global_logit[mask]
    return g if experts is None else (1. - weight) * g + weight * experts[region][mask]


def probabilities(global_logit, expert_logits, membership, recipe):
    global_logit = np.asarray(global_logit, dtype=np.float64)
    result = affine(global_logit, recipe["global"])
    total = np.zeros_like(result)
    count = np.zeros(len(result), dtype=int)
    for r, fit in recipe["regions"].items():
        mask = np.asarray(membership[r], dtype=bool)
        z = mixed_logit(global_logit, expert_logits, r, recipe["weights"][r], mask)
        total[mask] += affine(z, fit)
        count += mask
    use = count > 0
    result[use] = total[use] / count[use]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite routed probability.")
    return result
