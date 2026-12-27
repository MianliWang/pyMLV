import numpy as np
from matplotlib import colormaps

from MLVcode._histograms import contour_lengths, vectors
from MLVcode.computeCurvature import computeCurvature
from MLVcode.computeLength import _contours
from MLVcode.computeOrientation import computeOrientation


def _segment_values(vecLD, name):
    """Align one value with each independent segment, preserving cached data."""
    contours = _contours(vecLD)
    if name == "length":
        lengths = contour_lengths(vecLD.copy())
        values = [np.full(len(lines), length) for lines, length in zip(contours, lengths)]
    elif name in ("orientation", "curvature"):
        key = name + "s"
        if key not in vecLD:
            compute = computeOrientation if name == "orientation" else computeCurvature
            vecLD = compute(vecLD.copy())
        values = vectors(vecLD[key], len(contours))
    else:
        raise ValueError(f"Unknown property: {name}")
    for segments, row in zip(contours, values):
        if len(row) != len(segments) or not np.all(np.isfinite(row)):
            raise ValueError(f"Expected one finite {name} per segment")
        if name != "orientation" and np.any(row < 0):
            raise ValueError(f"Negative {name} values are not supported")
    return contours, values


def computeColorIndex(vecLD, property):
    """
    Computes a color index for drawing line drawings with their properties.
    Used by drawLinedrawingProperty and drawAllProperties.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing with its properties computed.
        property (str): One of 'length', 'curvature', 'orientation'.

    Returns:
        tuple: A tuple containing:
            - colorIdx (list): A list with one vector per cell, specifying one-based indices (1 to 256).
            - cmap: Matplotlib colormap. Use cmap(indices - 1) to look up colors.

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
    name = property.lower()
    _, values = _segment_values(vecLD, name)
    cmap = colormaps["hsv" if name == "orientation" else "jet"].resampled(256)
    if name == "orientation":
        scaled = [np.mod(v, 180) / 180 for v in values]
    else:
        logs = [np.log10(v + 1) for v in values]
        if not any(v.size for v in logs):
            return [np.empty(0, dtype=int) for v in logs], cmap
        low = min(v.min() for v in logs if v.size)
        high = max(v.max() for v in logs if v.size)
        if name == "curvature" and 0.8 * high > low:
            high *= 0.8
        if high == low:
            return [np.ones(v.size, dtype=int) for v in logs], cmap
        scaled = [(v - low) / (high - low) for v in logs]

    # Keep the original public index convention, including MATLAB's half-up
    # rounding. Subtract one when using these as Matplotlib lookup indices.
    return [np.floor(255 * np.clip(v, 0, 1) + 0.5).astype(int) + 1 for v in scaled], cmap
