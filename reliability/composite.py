"""D. Composite Reliability"""

from .output_scores import EPS


def composite_scores(components, stats):
    """Fixed (mean, std) per component from clean training windows."""
    def standardized(key):
        mean, std = stats[key]
        return (components[key] - mean) / (std + EPS)

    # Single-Pass Composite (NA) — Margin + TA + TC + LC
    margin, ta, tc, lc = map(standardized, ("Margin", "TA", "TC", "LC"))
    na = (margin + ta + tc + lc) / 4
    scores = {"NA": na}

    # Full Composite (NA + AC) — equal weights for the five components
    if "AC" in components:
        ac = standardized("AC")
        scores["Full"] = (4 * na + ac) / 5
    return scores
