import numpy as np

from MLVcode.allLDHistogramsToTable import allLDHistogramsToTable
from MLVcode.histogramToTable import histogramToTable as histogramToTable


def predictContoursByStatsModel(vecLD, Mdl):
    """
    Predict one score per contour with a regression model fitted on named columns.

    Mdl.feature_names_in_ determines the column order and subset, for example
    ['ori_1', 'juncType_T', 'curv_4']. The drawing must contain the corresponding
    normalized contour histograms. Return scores in drawing order.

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
        "par": "parallelismNormHistograms", "mir": "mirrorNormHistograms",
        "sep": "separationNormHistograms", "len": "normLengthHistograms",
        "ori": "normOrientationHistograms", "curv": "normCurvatureHistograms",
        "juncType": "normJunctionContourHistograms",
    }
    if not hasattr(Mdl, "feature_names_in_"):
        raise ValueError("Expected a model trained with named features (feature_names_in_)")
    predictors = list(Mdl.feature_names_in_)
    prefixes = list(dict.fromkeys(name.partition("_")[0] for name in predictors))
    unknown = [prefix for prefix in prefixes if prefix not in fields]
    if unknown:
        raise ValueError(f"Unknown histogram predictors: {unknown}")

    n = int(np.asarray(vecLD["numContours"]).item())
    if not n:
        return np.empty(0)
    table = allLDHistogramsToTable(vecLD, [fields[key] for key in prefixes], prefixes)
    missing = [name for name in predictors if name not in table]
    if missing:
        raise ValueError(f"Missing histogram columns: {missing}")
    if len(table) != n:
        raise ValueError("Expected one row of predictors per contour")
    scores = np.asarray(Mdl.predict(table.loc[:, predictors]))
    if scores.shape not in ((n,), (n, 1)):
        raise ValueError("Expected one predicted score per contour")
    return scores.reshape(-1)
