import numpy as np
from scipy.spatial import KDTree

from MLVcode.computeLength import _contours, _lengths, _new_drawing
from MLVcode.getDistanceFromLineSegment import _straight_sections


def _deduplicate(contours):
    # Repeated vertices do not affect either nearest-neighbor test.
    points = [lines.reshape(-1, 2) for lines in contours]
    bounds = np.full((len(points), 4), np.nan)
    for i, xy in enumerate(points):
        if len(xy):
            bounds[i] = np.r_[xy.min(axis=0), xy.max(axis=0)]

    # Prefer longer contours, breaking ties in favor of the later contour
    # as in the MATLAB two-contour case. A rejected duplicate must never
    # remove the survivor, even when three or more copies overlap.
    # Match MATLAB's shortest-first accumulation. Reversing a contour
    # must not break a true tie through floating-point reduction order.
    lengths = [np.cumsum(np.sort(length))[-1] if length.size else 0.0
               for length in _lengths(contours)]
    pending = np.ones(len(points), dtype=bool)
    keep = np.zeros(len(points), dtype=bool)
    for i in sorted(range(len(points)), key=lambda k: (lengths[k], k), reverse=True):
        if not pending[i]:
            continue
        pending[i] = False
        keep[i] = True
        # If either directed vertex distance reaches one pixel, the
        # contours are distinct. Reject distant bounding boxes cheaply.
        near = np.all(np.abs(bounds - bounds[i]) < 1, axis=1)
        candidates = np.flatnonzero(pending & near)
        if not len(candidates):
            continue
        tree = KDTree(points[i])
        for j in candidates:
            if (np.all(tree.query(points[j])[0] < 1)
                    and np.all(KDTree(points[j]).query(points[i])[0] < 1)):
                pending[j] = False
    return [lines for lines, retain in zip(contours, keep) if retain]


def removeDuplicatedContours(vecLD):
    """
    Return a fresh drawing with overlapping contours removed.

    For a duplicate, every vertex of each contour must be strictly less
    than one pixel from a vertex of the other. Keep the longest candidate,
    preferring the later contour on a tie. Emit survivors in input order.
    """
    return _new_drawing(vecLD, _deduplicate(_contours(vecLD)))


def _merge_contour(lines, threshold):
    if len(lines) < 2:
        return lines
    # Never join two disconnected runs by introducing a new line.
    gaps = np.flatnonzero(np.any(lines[:-1, 2:] != lines[1:, :2], axis=1)) + 1
    merged = []
    for run in np.split(lines, gaps):
        if len(run) == 1:
            merged.append(run[0])
            continue
        points = np.vstack((run[:, :2], run[-1, 2:]))
        for start, stop in _straight_sections(points, threshold):
            merged.append(np.concatenate((points[start], points[stop - 1])))
    return np.asarray(merged)


def mergeLineSegments(vecLD, threshParam):
    """
    Merge nearly collinear sections of each contour, then remove duplicates.

    threshParam is the threshold in pixels for the mean perpendicular
    distance of intermediate vertices to the line through the endpoints.
    As in MATLAB, a final tail of at most two points joins the last section.
    Return a fresh drawing without measurements from the old geometry.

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
    threshold = float(np.asarray(threshParam).item())
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshParam must be a finite nonnegative distance")
    merged = [_merge_contour(lines, threshold) for lines in _contours(vecLD)]
    return _new_drawing(vecLD, _deduplicate(merged))
