"""Augmentation, VICReg and learning-rate rules used by PathGN."""
import math
import torch
from torch.nn import functional as F


def augment_pair(g, n, *, feature_dropout, noise_std, view_dropout, generator):
    def augment(x):
        if feature_dropout > 0:
            keep = torch.rand(x.shape, device=x.device, generator=generator) >= feature_dropout
            x = x * keep.to(x.dtype) / (1 - feature_dropout)
        if noise_std > 0:
            x = x + torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator) * noise_std
        return x
    g, n = augment(g), augment(n)
    if view_dropout > 0:
        probability = torch.rand(len(g), device=g.device, generator=generator)
        g = g * (probability >= view_dropout / 2).to(g.dtype).unsqueeze(1)
        keep_n = (probability < view_dropout / 2) | (probability >= view_dropout)
        n = n * keep_n.to(n.dtype).unsqueeze(1)
    return g, n


def vicreg_loss(z1, z2, coefficients, variance_epsilon, std_target):
    if len(z1) < 2:
        raise ValueError("Sample covariance is undefined for a one-member batch")
    invariance = (z1 - z2).square().mean()
    variance = 0.5 * sum(F.relu(std_target - (z.var(0, unbiased=False) + variance_epsilon).sqrt()).mean()
                         for z in (z1, z2))
    covariance = z1.new_zeros(())
    for z in (z1, z2):
        centered = z - z.mean(0)
        cov = centered.T @ centered / (len(z) - 1)
        off_diagonal = cov - torch.diag_embed(torch.diagonal(cov))
        covariance = covariance + off_diagonal.square().sum() / z.shape[1]
    total = coefficients[0] * invariance + coefficients[1] * variance + coefficients[2] * covariance
    return total, {"invariance": invariance, "variance": variance, "covariance": covariance}


def lr_factor(step, total_steps, warmup_steps, minimum):
    if step<=warmup_steps: return step/max(1,warmup_steps)
    fraction = min(1.,(step-warmup_steps)/max(1,total_steps-warmup_steps))
    return minimum+(1-minimum)*(1+math.cos(math.pi*fraction))/2


def _parameter_groups(model, lrs):
    groups = [[], [], []]
    for name, param in model.named_parameters():
        index = 0 if name.startswith(("gpn_tower.", "ntv3_tower.")) else 2 if name.startswith("head.") else 1
        groups[index].append(param)
    return [{"params": params, "lr": lr} for params, lr in zip(groups, lrs)]
