import numpy as np

from MLVcode._histograms import contour_lengths, vectors
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.computeCurvature import computeCurvature
from MLVcode.computeLength import _contours, _new_drawing
from MLVcode.computeOrientation import computeOrientation
from MLVcode.getHorizontalVerticalStats import _horizontal_vertical
from MLVcode.getJunctionStats import getJunctionStats


def _split_ranked(vecLD, scores, fraction):
    """Apply the same whole-contour length budget at both ends of a ranking."""
    if np.ndim(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be a number between 0 and 1")
    contours = _contours(vecLD)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(contours):
        raise ValueError("Expected one score per contour")
    order = np.argsort(scores, kind="stable")
    lengths = contour_lengths(vecLD)[order]
    if fraction == 1:
        top = bottom = order
    else:
        budget = fraction * lengths.sum()
        bottom = order[np.cumsum(lengths) <= budget]
        top = order[np.cumsum(lengths[::-1])[::-1] <= budget]

    def subset(indices, side):
        result = _new_drawing(vecLD, [contours[i] for i in indices])
        method = np.asarray(vecLD.get("lineMethod", [])).reshape(-1)
        label = f"split {side} {fraction:g}"
        result["lineMethod"] = f"{method[0]} - {label}" if method.size else label
        return computeContourProperties(result)

    return subset(top, "top"), subset(bottom, "bottom")


def _criterion(vecLD, key, lengths):
    n = len(lengths)
    if key == "length":
        return lengths
    if key == "random":
        return np.random.permutation(n)
    if key == "junctions":
        if "junctionContourHistograms" not in vecLD:
            getJunctionStats(vecLD)
        return np.sum(vecLD["junctionContourHistograms"], axis=1)
    if key in ("parallelism", "mirror", "separation", "taper"):
        means = np.asarray(vecLD[key + "Means"], dtype=float).reshape(-1)
        if means.size != n:
            raise ValueError(f"Expected one {key} mean per contour")
        return means * lengths

    if key == "orientation":
        if "orientations" not in vecLD:
            computeOrientation(vecLD)
        values = [_horizontal_vertical(a) for a in vectors(vecLD["orientations"], n)]
    elif key == "curvature":
        if "curvatures" not in vecLD:
            computeCurvature(vecLD)
        values = vectors(vecLD["curvatures"], n)
    else:
        raise ValueError(f"Unknown property: {key}")

    contour_lengths(vecLD, need_segments=True)
    scores = np.empty(n)
    for i, (steps, value) in enumerate(zip(vectors(vecLD["lengths"], n), values)):
        valid = steps > 0
        scores[i] = np.sum(steps[valid] * value[valid])
    return scores


def splitLDbyProperties(vecLD, properties, fraction=0.5, weights=None):
    """
    Split whole contours by a weighted sum of ranks. Return (topLD, bottomLD).

    Rank by length, length-weighted curvature or horizontal minus vertical
    alignment, number of junctions, or a random permutation. Precomputed
    parallelism, mirror, separation and taper means are weighted by length.
    Each output uses at most fraction of the drawing's total length.

    -----------------------------------------------------
    This function is part of the Mid Level Vision Toolbox:
    http://www.mlvtoolbox.org

    Python Implementation: Aravind Narayanan
    Original MATLAB Implementation: Dirk Bernhardt-Walther
    Copyright: Dirk Bernhardt-Walther
    University of Toronto, Toronto, Ontario, Canada, 2024

    Contact: dirk.walther@gmail.com
    -----------------------------------------------------
    """
    properties = np.asarray(properties).reshape(-1)
    if weights is None or np.size(weights) == 0:
        weights = np.ones(len(properties))
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if len(weights) != len(properties):
        raise ValueError("Expected one weight per property")

    lengths = contour_lengths(vecLD)
    total = np.zeros(len(lengths))
    for prop, weight in zip(properties, weights):
        values = _criterion(vecLD, prop.lower(), lengths)
        order = np.argsort(values, kind="stable")
        total[order] += weight * np.arange(1, len(lengths) + 1)
    return _split_ranked(vecLD, total, fraction)
