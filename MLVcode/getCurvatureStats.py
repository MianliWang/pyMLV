import numpy as np

from MLVcode._histograms import (
    bin_count, contour_lengths, log_bins, store_rows, vectors, weighted_rows,
)
from MLVcode.computeCurvature import computeCurvature


def getCurvatureStats(vecLD, numBins=8, minmaxCurvature=None):
    """
    Computes the curvature histogram with logarithmically scaled bins, weighted by segment length.

    Input:
        vecLD - vectorized line drawing
        numBins - number of histogram bins; default: 8
        minmaxCurvature - the minimum and maximum curvature: used as the lower bound of the histogram
                          (default: [0, 90])

    Output:
        vecLD - the line drawing structure with curvature histogram added for each contour
        curvatureHistogram - the histogram of curvature of line segments,
                              weighted by their lengths
        bins - a vector with the bin centers
        shortName - 'curv'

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
    if minmaxCurvature is None or np.size(minmaxCurvature) == 0:
        minmaxCurvature = [0, 90]
    edges, bins = log_bins(minmaxCurvature, count)
    if "curvatures" not in vecLD:
        computeCurvature(vecLD)
    lengths = contour_lengths(vecLD, need_segments=True)
    curvature = vectors(vecLD["curvatures"], lengths.size)
    rows = weighted_rows(vecLD, [np.log10(v + 1) for v in curvature], edges)
    total = store_rows(vecLD, "curvature", rows, bins, lengths)
    return vecLD, total, bins, "curv"
