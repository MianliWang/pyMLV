import numpy as np

from MLVcode.computeLength import _contours, _lengths, _new_drawing
from MLVcode.segmentContoursAtJunctions import segmentContoursAtJunctions


def splitLDmiddleSegmentsVsJunctions(vecLD):
    """
    Divides the contours into middle segments between junctions and the end
    quarters of the segments around junctions.

    Parameters:
    - vecLD: The vectorized line drawing to be split.

    Returns:
    - middleLD: Vectorized line drawing with the middle segments.
    - junctionLD: Vectorized line drawing with segments at the junctions.

    This functionality was utilized in the research:
    John Wilder, Sven Dickinson, Allan Jepson, Dirk B. Walther,
    "Spatial relationships between contours impact rapid scene classification."
    Journal of Vision 2018;18(8):1. doi: https://doi.org/10.1167/18.8.1.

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
    contours = _contours(segmentContoursAtJunctions(vecLD))
    middle = []
    ends = []
    for lines, lengths in zip(contours, _lengths(contours)):
        if not np.any(lengths):
            continue
        stop = np.cumsum(lengths)
        start = np.r_[0.0, stop[:-1]]
        limits = stop[-1] * np.array([0.0, 0.25, 0.75, 1.0])
        # Clip each segment's arc-length interval to the three ranges.
        # This also handles exact vertices and two cuts on the same line.
        for low, high, output in zip(limits[:-1], limits[1:], (ends, middle, ends)):
            take = (stop > low) & (start < high) & (lengths > 0)
            piece = lines[take]
            direction = piece[:, 2:] - piece[:, :2]
            first = np.maximum(0, low - start[take]) / lengths[take]
            last = np.maximum(0, stop[take] - high) / lengths[take]
            piece[:, :2] += first[:, None] * direction
            piece[:, 2:] -= last[:, None] * direction
            output.append(piece)

    return _new_drawing(vecLD, middle), _new_drawing(vecLD, ends)
