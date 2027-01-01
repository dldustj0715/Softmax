"""B. Internal Temporal Evidence"""

from .output_scores import entropy_confidence


def temporal_evidence(h, weight, top2):
    """Local class evidence from the shared classifier, [B, L, C]."""
    e = h.transpose(1, 2) @ weight.T
    indices = top2[:, None, :].expand(-1, e.size(1), -1)
    e1, e2 = e.gather(-1, indices).unbind(dim=-1)

    # Temporal Agreement (TA)
    ta = (e.argmax(dim=-1) == top2[:, :1]).float().mean(dim=1)
    # Pairwise Temporal Consistency (TC)
    tc = (e1 > e2).float().mean(dim=1)
    # Local Certainty (LC)
    lc = entropy_confidence(e.softmax(dim=-1)).mean(dim=1)
    return {"TA": ta, "TC": tc, "LC": lc}
