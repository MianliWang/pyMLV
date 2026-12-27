import numpy as np

from MLVcode.computeJunctions import computeJunctions
from MLVcode.computeLength import _contours, _new_drawing


def _cut_points(vecLD, contours):
    junctions = vecLD.get("junctions")
    if isinstance(junctions, dict):
        junctions = [junctions]
    # MATLAB stores one-based IDs. A squeezed MAT drawing has a cell
    # array of contours and arrays of IDs. Recompute those junctions
    # instead of guessing the index base from the smallest ID.
    cells = vecLD["contours"]
    from_mat = isinstance(cells, np.ndarray) and cells.dtype == object
    if (junctions is None or isinstance(junctions, np.ndarray)
            or (from_mat and any(isinstance(j["contourIDs"], np.ndarray)
                                 for j in junctions))):
        junctions = computeJunctions(dict(vecLD))["junctions"]

    cuts = [{} for _ in contours]
    for j in junctions:
        position = np.asarray(j["position"], dtype=float).reshape(2)
        if len(j["contourIDs"]) != len(j["segmentIDs"]):
            raise ValueError("Expected a segment index for each contour index")
        for c, s in zip(j["contourIDs"], j["segmentIDs"]):
            if not (0 <= c < len(contours) and 0 <= s < len(contours[c])):
                raise ValueError("Invalid junction contour or segment index")
            cuts[c].setdefault(s, []).append(position)
    return cuts


def segmentContoursAtJunctions(vecLD):
    """
    Creates a new line drawing with contours segmented at junction points.

    This function processes a vectorized line drawing, identifying and segmenting contours at junction points.
    The resulting contours terminate at junction points.

    Args:
        vecLD (dict): The vectorized line drawing data structure with junctions already computed.
                      If there is no 'junctions' key in the dict, junctions will be computed.

    Returns:
        dict: The new line drawing data structure with contours split at junctions.

    Notes:
    - The function assumes that `vecLD` is a dictionary-like structure that may contain a key 'junctions'
      with zero-based index lists. Missing or MATLAB junctions are recomputed.
    - This function is useful for preparing line drawings for analyses that require understanding of contour
      intersections and terminations.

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
    contours = _contours(vecLD)
    cuts = _cut_points(vecLD, contours)
    result = []
    for lines, by_segment in zip(contours, cuts):
        if not by_segment:
            result.append(lines)
            continue
        piece = []
        for s, line in enumerate(lines):
            start, end = line[:2], line[2:]
            points = by_segment.get(s, [])
            # A line can cross several other contours. Traverse the cuts
            # in the direction of this segment, independent of detector order.
            points.sort(key=lambda p: np.sum((p - start) ** 2))
            for point in points:
                if np.any(start != point):
                    piece.append(np.concatenate((start, point)))
                if piece:
                    result.append(np.asarray(piece))
                    piece = []
                start = point
            # At a shared vertex both adjacent segments can reference
            # the same junction. Avoid creating empty or zero-length cuts.
            if s == len(lines) - 1 and points and np.linalg.norm(start - end) <= 0.01:
                continue
            if np.any(start != end):
                piece.append(np.concatenate((start, end)))
        if piece:
            result.append(np.asarray(piece))
    return _new_drawing(vecLD, result)
