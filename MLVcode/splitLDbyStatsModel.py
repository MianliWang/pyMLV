from MLVcode.predictContoursByStatsModel import predictContoursByStatsModel
from MLVcode.splitLDbyProperties import _split_ranked


def splitLDbyStatsModel(vecLD, Mdl, fraction):
    """
    Split a drawing by predicted contour scores. Return (topLD, bottomLD).

    Mdl must expose feature_names_in_ and predict. Each output contains whole
    contours totaling at most fraction of the original drawing's arc length.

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
    scores = predictContoursByStatsModel(vecLD, Mdl)
    return _split_ranked(vecLD, scores, fraction)
