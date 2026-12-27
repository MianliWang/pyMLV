import numpy as np

from MLVcode._histograms import bin_count, contour_lengths, store_rows, vectors, weighted_rows
from MLVcode.computeOrientation import computeOrientation


def getOrientationStats(vecLD, numBins=8):
    """
    Computes the orientation histogram of a vectorized line drawing, weighted by segment length.

    This function calculates the histogram of orientations of line segments in a vectorized line
    drawing (vecLD). The histogram is weighted by the length of each line segment. The number of
    bins for the histogram can be specified.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        numBins (int, optional): Number of histogram bins. Defaults to 8.

    Returns:
        tuple: A tuple (vecLD, oriHistogram, bins, shortName) where:
            vecLD (LineDrawingStructure): The updated line drawing structure with orientation histogram added.
            oriHistogram (numpy.ndarray): The histogram of orientations of line segments, weighted by their lengths.
            bins (numpy.ndarray): A vector with the bin centers.
            shortName (str): A short name identifier for the histogram, 'ori'.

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
    width = 180 / count
    bins = np.arange(count) * width
    edges = np.arange(count + 1) * width - width / 2
    angles = vectors(vecLD["orientations"], lengths.size)
    wrapped = [(angle + width / 2) % 180 - width / 2 for angle in angles]
    rows = weighted_rows(vecLD, wrapped, edges)
    total = store_rows(vecLD, "orientation", rows, bins, lengths)
    # Retain the original Python spelling for existing notebooks.
    vecLD["normOrientstionHistograms"] = vecLD["normOrientationHistograms"]
    return vecLD, total, bins, "ori"
