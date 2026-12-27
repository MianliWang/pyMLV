import numpy as np

from MLVcode.getBranchDerivative import _difference, getBranchDerivative
from MLVcode.getDistanceFromLineSegment import _straight_sections


def _mean3(values):
    """Centered three-sample moving mean with truncated end windows."""
    if len(values) < 2:
        return values.copy()
    result = np.convolve(values, np.ones(3), mode="full")[1:-1]
    result[1:-1] /= 3
    result[[0, -1]] /= 2
    return result


def _straightness(points):
    """Fit overlapping straight sections using the toolbox's one-pixel tolerance."""
    scores = np.zeros(len(points))
    for start, stop in _straight_sections(points, 1):
        scores[start:stop] = 1 - 1 / (stop - start)
    return scores


def computeMATpropertyPerBranch(curBranch, prop, K=5):
    """
    Computes the specified MAT property for a particular skeletal branch.

    Parameters:
    - curBranch: The skeletal branch for which the property should be computed.
    - prop (str): One of 'parallelism', 'separation', 'taper', 'mirror'.
      Taper uses three-point moving means instead of MATLAB's adaptive smoother.
    - K (int, optional): The length of the window on the skeletal branch for computing
                         the property. Default is 5.

    Returns:
    - result: A one-dimensional score array aligned with the branch points.

    Note:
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
    if not isinstance(K, (int, np.integer)) or K < 0:
        raise ValueError("K must be a nonnegative integer")
    radius, dr, dx, dy = getBranchDerivative(curBranch)
    count = len(radius)
    result = np.zeros(count)
    prop = prop.lower()
    if prop in ("parallelism", "taper"):
        # Taper compares axis length with the variation of the radius slope.
        # Use a fixed three-point smoother in place of MATLAB's automatic
        # smoothdata window, which can vary with the input.
        variation = dr if prop == "parallelism" else _mean3(_difference(_mean3(dr)))
        axis = np.hypot(dx, dy)
        arc = np.hypot(axis, variation)
        for i in range(1, count - 1):
            k = min(K, i, count - 1 - i)
            window = slice(i - k, i + k + 1)
            length = arc[window].sum()
            if length:
                result[i] = axis[window].sum() / length
    elif prop == "separation":
        # Zero-radius points sit on the original contour, with no separation.
        valid = radius > 0
        result[valid] = 1 - 1 / radius[valid]
    elif prop == "mirror":
        if count > 3:
            result = _straightness(np.column_stack((curBranch["X"], curBranch["Y"])))
    else:
        raise ValueError(f"Unknown property: {prop}")
    return _mean3(result) ** 10
