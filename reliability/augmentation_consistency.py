"""C. Perturbation-Based Evidence"""

import torch

from .output_scores import EPS


def augmentation_consistency(model, x, p):
    """Augmentation Consistency (AC). Keep the original prediction."""
    transforms = (0.98 * x, 1.02 * x, x.roll(1, dims=-1))
    log_p = p.clamp_min(EPS).log()
    divergences = []
    for x_aug in transforms:
        logits_aug, _ = model(x_aug)
        q = logits_aug.softmax(dim=-1)
        log_q = q.clamp_min(EPS).log()
        # Symmetric KL divergence
        skl = 0.5 * ((p - q) * (log_p - log_q)).sum(dim=-1)
        divergences.append(skl)
    return torch.exp(-torch.stack(divergences).mean(dim=0))
