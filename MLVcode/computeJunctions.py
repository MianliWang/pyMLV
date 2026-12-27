from MLVcode.cleanupJunctions import cleanupJunctions
from MLVcode.computeJunctionAnglesTypes import _classify
from MLVcode.computeLength import _assign_lengths, _contours
from MLVcode.computeOrientation import _orientations
from MLVcode.detectJunctions import _detect


def _assign_junctions(vecLD, contours):
    raw = _detect(contours, vecLD["contourLengths"][:, 0])
    vecLD["junctions"] = _classify(
        cleanupJunctions(raw), contours, vecLD["orientations"]
    )


def computeJunctions(vecLD):
    """
    Computes all junctions between contours in the vectorized line drawing vecLD.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.

    Returns:
        LineDrawingStructure: A vector LD of structs with junction information added.

    Output Structure:
        Each junction consists of the following information:
        - contourIDs (list): Vector of zero-based IDs of contours involved in the junction.
        - segmentIDs (list): Vector of zero-based IDs of the segments within these contours.
        - position (list): Location of the junction [x, y].
        - angles (array): Gaps between successive rays in degrees.
        - minAngle, maxAngle (float): Smallest and largest gaps.
        - type (str): Based on the largest angle a, one of: 'T', 'Y', 'X', 'Arrow', 'Star'.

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
    _assign_junctions(vecLD, contours)
    return vecLD
