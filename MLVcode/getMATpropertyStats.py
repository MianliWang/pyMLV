import numpy as np

from MLVcode._histograms import (
    bin_count, center_counts, contour_lengths, normalize, vectors,
)


def getMATpropertyStats(vecLD, prop, numBins=8):
    """
    Count finite medial axis transform scores for each contour.

    Return the updated drawing, aggregate counts, bin centers, and the first
    three characters of prop. Like MATLAB hist, ties go to the lower bin.
    Both flat lists and MATLAB-style cells of pixel scores are accepted.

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
    edges = np.linspace(0, 1, count + 1)
    bins = (edges[:-1] + edges[1:]) / 2
    lengths = contour_lengths(vecLD)
    rows = np.zeros((len(lengths), count))
    for c, scores in enumerate(vectors(vecLD[prop], lengths.size)):
        rows[c] = center_counts(scores, edges)
    total = rows.sum(axis=0)
    vecLD[prop + "Bins"] = bins
    vecLD[prop + "Histograms"] = rows
    vecLD[prop + "NormHistograms"] = normalize(rows, lengths[:, None])
    vecLD[prop + "SumHistogram"] = total
    vecLD[prop + "NormSumHistogram"] = normalize(total, lengths.sum())
    return vecLD, total, bins, prop[:3]
