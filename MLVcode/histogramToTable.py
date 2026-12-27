from numbers import Real

import numpy as np
import pandas as pd


def histogramToTable(histogram, shortName, bins=None):
    """
    Return a DataFrame with columns named shortName_bin, one row per histogram.

    A one-dimensional histogram represents a single drawing. If bin names
    are omitted the columns are numbered starting at one.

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
    rows = np.atleast_2d(histogram)
    if rows.ndim != 2:
        raise ValueError("Expected a histogram vector or matrix")
    width = rows.shape[1]
    if bins is None or np.size(bins) == 0:
        labels = range(1, width + 1)
    else:
        labels = np.asarray(bins, dtype=object).reshape(-1)
        if len(labels) != width:
            raise ValueError("Expected one bin name per histogram column")
    columns = []
    for value in labels:
        if isinstance(value, Real):
            value = f"{value:g}"
        elif not isinstance(value, str):
            raise ValueError("Bin names must be numbers or strings")
        columns.append(f"{shortName}_{value}")
    return pd.DataFrame(rows, columns=columns)
