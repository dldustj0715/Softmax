"""A. Output-Based Reliability Scores"""

import math

EPS = 1e-8


def entropy_confidence(p):
    """Predictive Entropy expressed as confidence, 1 - H(p) / log(C)."""
    entropy = -(p * p.clamp_min(EPS).log()).sum(dim=-1)
    return 1 - entropy / math.log(p.size(-1))


def output_scores(logits):
    p = logits.softmax(dim=-1)
    z, top2 = logits.topk(2, dim=-1)
    z1, z2 = z.unbind(dim=-1)

    # Normalized Logit Margin
    margin = (z1 - z2) / (z1.abs() + z2.abs() + EPS)
    scores = {
        "MSP": p.amax(dim=-1),  # Maximum Softmax Probability
        "Entropy": entropy_confidence(p),
        "Margin": margin,
    }
    return scores, p, top2
