import numpy as np

from MLVcode._histograms import contour_lengths, vectors
from MLVcode.computeCurvature import computeCurvature
from MLVcode.computeLength import _contours
from MLVcode.computeOrientation import computeOrientation
from MLVcode.getJunctionStats import getJunctionStats


def averageProperty(vecLD, property):
    """
    Computes the average value of a specified property over an entire vectorized line drawing.

    This function calculates the mean of a specified property across all contours or
    segments in a vectorized line drawing. The property to be averaged can be one of
    several types, such as orientation, length, curvature, junctions, mirror, parallelism,
    or separation.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        property (str): A string indicating the property to be computed. Valid options include:
            - 'orientation': Concatenate all straight line segments and return the orientation
              of the resulting vector in degrees.
            - 'length': Average of the lengths of the individual contours in pixels.
            - 'curvature': Mean curvature over all line segments, weighted by the number of
              pixels in the segments, in degrees per pixel.
            - 'junctions': Number of junctions per 10,000 pixels, computed as the sum over
              normJunctionTypeHistogram.
            - 'mirror', 'parallelism', 'separation': Average value over all contour pixels,
              a number between 0 and 1.

    Returns:
        float: The mean value of the specified property according to the descriptions above.

    Notes:
    - The computation of the average property varies based on the type of property specified.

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
    key = property.lower()
    if key == "orientation":
        if "orientations" not in vecLD:
            computeOrientation(vecLD)
        contours = _contours(vecLD)
        orientations = vectors(vecLD["orientations"], len(contours))
        total = np.zeros(2)
        for segments, angles in zip(contours, orientations):
            delta = segments[:, 2:] - segments[:, :2]
            # Reverse the second half-circle, including leftward segments.
            delta[angles >= 180] *= -1
            total += delta.sum(axis=0)
        return np.degrees(np.arctan2(-total[1], total[0])) % 180

    if key == "length":
        lengths = contour_lengths(vecLD)
        return lengths.mean() if lengths.size else np.nan

    if key == "curvature":
        if "curvatures" not in vecLD:
            computeCurvature(vecLD)
        lengths = contour_lengths(vecLD, need_segments=True)
        weights = vectors(vecLD["lengths"], lengths.size)
        values = vectors(vecLD["curvatures"], lengths.size)
        total = 0.0
        for weight, value in zip(weights, values):
            valid = weight > 0
            total += np.dot(weight[valid], value[valid])
        return total / lengths.sum() if lengths.sum() else np.nan

    if key == "junctions":
        if "normJunctionTypeHistogram" not in vecLD:
            getJunctionStats(vecLD)
        return np.sum(vecLD["normJunctionTypeHistogram"])

    if key in ("mirror", "parallelism", "separation"):
        values = np.asarray(vecLD[key + "_allScores"], dtype=float)
        return values.mean() if values.size else np.nan

    raise ValueError("Unknown property string: " + property)
