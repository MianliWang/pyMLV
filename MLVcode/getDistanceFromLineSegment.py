import numpy as np


def getDistanceFromLineSegment(XY):
    """
    Return the mean perpendicular distance of the interior points from
    the line through the first and last rows of an N-by-2 point array.

    The toolbox measures distance to the infinite line in pixels.
    At most two points have no interior samples and return zero.
    Coincident endpoints follow the MATLAB horizontal-line convention.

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
    points = np.asarray(XY, dtype=float)
    if points.size == 0:
        return 0.0
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite N-by-2 coordinates")
    if len(points) <= 2:
        return 0.0

    x0, y0 = points[0]
    dx, dy = points[-1] - points[0]
    x, y = points[1:-1].T
    if dy == 0:
        distances = np.abs(y - y0)
    else:
        # Keep MATLAB's operation order. At the threshold even a rounding
        # difference can select a different starting point for the next fit.
        b = -dx / dy
        c = -(x0 + b * y0)
        distances = np.abs(x + b * y + c) / np.sqrt(1 + b * b)
    return float(np.cumsum(distances)[-1] / len(distances))


def _straight_sections(points, threshold):
    """Yield overlapping [start, stop) intervals as in MATLAB fitLineSegments."""
    start = 0
    while start + 2 < len(points):
        end = start + 2
        while end < len(points) - 2 and getDistanceFromLineSegment(points[start:end + 1]) <= threshold:
            end += 1
        # The toolbox folds a tail of at most two points into the final
        # section, even if a bend in this tail exceeds the threshold.
        stop = len(points) if end >= len(points) - 2 else end
        yield start, stop
        start = stop - 1
