import numpy as np

from MLVcode.computeLength import _assign_lengths, _contours
from MLVcode.computeOrientation import _orientations


def _assign_curvatures(vecLD):
    curvatures = []
    for lengths, angles in zip(vecLD["lengths"][0], vecLD["orientations"]):
        # A repeated vertex has no direction. Retain its index with zero
        # weight, using only nonzero steps to compute adjacent turns.
        valid = lengths > 0
        values = np.zeros_like(lengths)
        if np.count_nonzero(valid) > 1:
            gaps = np.abs(np.diff(angles[valid]))
            turns = np.minimum(gaps, 360 - gaps)
            # The final segment uses the previous turn and its own length.
            values[valid] = np.append(turns, turns[-1]) / lengths[valid]
        curvatures.append(values)
    vecLD["curvatures"] = curvatures


def computeCurvature(vecLD):
    """
    Computes curvature for the contours in the vectorized line drawing vecLD.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.

    Returns:
        LineDrawingStructure: A vector LD of structs with curvature information added.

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
    _assign_lengths(vecLD, contours)
    vecLD["orientations"] = _orientations(contours)
    _assign_curvatures(vecLD)
    return vecLD
