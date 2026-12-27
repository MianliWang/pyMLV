import numpy as np

from MLVcode.computeLength import _contours, _lengths
from MLVcode.lineIntersection import lineIntersection


def _detect(contours, contour_lengths, ae=1, re=0.3):
    eligible = [c for c, lines in enumerate(contours)
                if len(lines) and contour_lengths[c] >= ae]
    if len(eligible) < 2:
        return []

    lines = np.concatenate([contours[c] for c in eligible])
    sizes = [len(contours[c]) for c in eligible]
    contour_ids = np.repeat(eligible, sizes)
    segment_ids = np.concatenate([np.arange(size) for size in sizes])

    # Each segment can extend at most ae along either axis. Use padded
    # bounding boxes to skip distant pairs, retaining the exact intersection
    # test and contour/segment order for all remaining candidates.
    padding = ae + 8 * np.spacing(max(1.0, np.abs(lines).max()))
    lo = np.minimum(lines[:, :2], lines[:, 2:]) - padding
    hi = np.maximum(lines[:, :2], lines[:, 2:]) + padding
    junctions = []
    for q, line in enumerate(lines):
        refs = np.flatnonzero(
            (contour_ids > contour_ids[q])
            & (lo[:, 0] <= hi[q, 0]) & (hi[:, 0] >= lo[q, 0])
            & (lo[:, 1] <= hi[q, 1]) & (hi[:, 1] >= lo[q, 1])
        )
        for r in refs:
            position = lineIntersection(line, lines[r], re, ae)
            if position is not None:
                junctions.append({
                    "position": position.tolist(),
                    "contourIDs": [int(contour_ids[q]), int(contour_ids[r])],
                    "segmentIDs": [int(segment_ids[q]), int(segment_ids[r])],
                })
    return junctions


def detectJunctions(vec_ld, ae=1, re=0.3):
    """
    Detects any junctions between contours in the vectorized line drawing (vecLD).

    This function identifies junctions between contours based on specified
    absolute (AE) and relative (RE) epsilon values. Junction detection considers
    gaps between contours, using the minimum of the two epsilon measures for detection.

    Args:
        vec_ld (dict): The vectorized line drawing data structure.
        AE (float, optional): The absolute epsilon for detecting junctions across gaps,
                              in pixels. Default is 1 pixel.
        RE (float, optional): The relative epsilon for detecting junctions across gaps,
                              as a fraction of the participating line segment length.
                              Default is 0.3.

    Returns:
        list of dicts: A list where each element is a dict representing a junction. Each dict
                       contains the following keys:
                       - 'position': The [x, y] coordinates of the junction point.
                       - 'contourIDs': A list with the zero-based indices of the contours participating
                                       in this junction (always two for this function's output).
                       - 'segmentIDs': A list with the indices of the line segments within the
                                       participating contours.

    Notes:
    - This function is a part of junction detection in vectorized line drawings. Further processing
      might be necessary to refine or clean up the detected junctions.
    - For junction detection, the minimum of AE and RE measures is used.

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
    contours = _contours(vec_ld)
    totals = [lengths.sum() for lengths in _lengths(contours)]
    return _detect(contours, totals, ae, re)
