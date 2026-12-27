import numpy as np

from MLVcode._histograms import bin_count, contour_lengths, vectors, weighted_rows
from MLVcode.computeOrientation import computeOrientation


def _horizontal_vertical(angles):
    # Fold both diagonals to 45 degrees before evaluating the degree-based score.
    radians = np.deg2rad(np.abs((angles + 90) % 180 - 90))
    return np.cos(radians) - np.sin(radians)


def getHorizontalVerticalStats(vecLD, numBins=8):
    """
    Computes the histogram of horizontal-vertical as:
    (abs(cosd(orientation)) - abs(sind(orientation)))
    The histogram is weighted by segment length.

    Input:
        vecLD - vectorized line drawing
        numBins - number of histogram bins; default: 8

    Output:
        vecLD - the line drawing structure with individual orientation histograms added
        HorVerHistogram - the histogram of orientations of line segments, weighted
                          by their lengths
        bins - a vector with the bin centers
        shortName - 'horver'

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
    count = bin_count(numBins)
    if "orientations" not in vecLD:
        computeOrientation(vecLD)
    lengths = contour_lengths(vecLD, need_segments=True)
    edges = np.linspace(-1, 1, count + 1)
    bins = (edges[:-1] + edges[1:]) / 2
    angles = vectors(vecLD["orientations"], lengths.size)
    rows = weighted_rows(vecLD, [_horizontal_vertical(a) for a in angles], edges)
    vecLD["HorVerHistograms"] = vecLD["HorVerHistogram"] = rows
    vecLD["HorVerBins"] = bins
    vecLD["sumHorVerHistogram"] = rows.sum(axis=0)
    return vecLD, vecLD["sumHorVerHistogram"], bins, "horver"
