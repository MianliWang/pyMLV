import numpy as np

from MLVcode.splitLDbyProperties import _split_ranked


def splitLDbyHistogramWeights(vecLD, properties, fraction, histogramWeights):
    """
    Rank contours by the sum of their weighted histogram bins.

    Pass one weight vector per property (length, curvature, orientation or
    junctions). Use precomputed, unnormalized contour histograms. The top
    and bottom sets each use at most fraction of total contour length.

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
    fields = {
        "length": "lengthHistograms", "curvature": "curvatureHistograms",
        "orientation": "orientationHistograms", "junctions": "junctionContourHistograms",
    }
    properties = np.asarray(properties).reshape(-1)
    if len(properties) == 1:
        histogramWeights = [np.asarray(histogramWeights).reshape(-1)]
    if len(histogramWeights) != len(properties):
        raise ValueError("Expected one weight vector per property")

    n = int(np.asarray(vecLD["numContours"]).item())
    scores = np.zeros(n)
    for name, weights in zip(properties, histogramWeights):
        if name.lower() not in fields:
            raise ValueError(f"Unknown property: {name}")
        rows = np.asarray(vecLD[fields[name.lower()]], dtype=float)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if rows.shape != (n, len(weights)):
            raise ValueError(f"Expected one weight per {name} histogram bin")
        scores += rows @ weights
    return _split_ranked(vecLD, scores, fraction)
