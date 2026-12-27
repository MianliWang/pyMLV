import numpy as np

from MLVcode._histograms import bin_count, contour_lengths, log_bins, store_rows


def getLengthStats(vecLD, numBins=8, minmaxLength=None):
    """
    Bin whole contours by log10(1 + length), weighted by total contour length.

    The default bounds are 2 and the sum of the image dimensions. Values
    outside the range contribute to the nearest end bin. Return the updated
    drawing, histogram, bin centers on the original length scale, and 'len'.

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
    if minmaxLength is None or np.size(minmaxLength) == 0:
        minmaxLength = [2, np.sum(vecLD["imsize"], dtype=float)]
    edges, bins = log_bins(minmaxLength, count)
    lengths = contour_lengths(vecLD)
    indices = np.searchsorted(edges[1:-1], np.log10(lengths + 1), side="right")
    rows = np.zeros((len(lengths), count))
    rows[np.arange(len(lengths)), indices] = lengths
    total = store_rows(vecLD, "length", rows, bins, lengths)
    vecLD["lengthHistogram"] = rows
    vecLD["normLengthHistogram"] = vecLD["normLengthHistograms"]
    return vecLD, total, bins, "len"
