import numpy as np

from MLVcode.computeLength import _contours


def _orientations(contours):
    # Image y increases downwards. Subtract in floating point to preserve
    # subpixel coordinates and avoid wrap-around for unsigned images.
    return [
        np.degrees(np.arctan2(lines[:, 1] - lines[:, 3],
                              lines[:, 2] - lines[:, 0])) % 360
        for lines in contours
    ]


def computeOrientation(vecLD):
    """
    Computes orientations for the contours in the vectorized line drawing vecLD.

    Note that this function computes orientations from 0 to 360 degrees.
    To obtain orientation from 0 to 180, use mod(ori, 180).

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.

    Returns:
        LineDrawingStructure: A vector LD of structs with orientation information added.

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
    vecLD["orientations"] = _orientations(_contours(vecLD))
    return vecLD
