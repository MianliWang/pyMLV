import numpy as np
import pandas as pd

from MLVcode.histogramToTable import histogramToTable


def allLDHistogramsToTable(vecLD, imageFeatures, shortNames):
    """
    Combine named histogram fields, one row per drawing or per contour.

    Supply one short name for each field. 'juncType' uses junction labels
    for the column suffixes. Other columns are numbered from one.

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
    features = np.asarray(imageFeatures).reshape(-1)
    names = np.asarray(shortNames).reshape(-1)
    if len(features) != len(names):
        raise ValueError("Expected one short name per feature")
    if not len(features):
        return pd.DataFrame()

    drawings = np.asarray(vecLD, dtype=object).reshape(-1)
    tables = []
    for drawing in drawings:
        columns = []
        for feature, name in zip(features, names):
            bins = drawing["junctionTypeBins"] if name == "juncType" else None
            data = histogramToTable(drawing[feature], name, bins)
            if columns and len(data) != len(columns[0]):
                raise ValueError("Histogram features must have equal row counts")
            columns.append(data)
        tables.append(pd.concat(columns, axis=1))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
