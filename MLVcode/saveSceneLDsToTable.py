from pathlib import Path

import numpy as np
import pandas as pd

from MLVcode.allLDHistogramsToTable import allLDHistogramsToTable
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.getContourPropertiesStats import getContourPropertiesStats
from MLVcode.load_mat import load_drawings


def saveSceneLDsToTable(csvFileName, *, data_dir=".", trust_npy=False):
    """
    Export the six TorontoScenes categories and return (table, drawings).

    Read <category>_vecLD.mat in data_dir, recomputing statistics from
    geometry. Legacy vecLD_<category>.npy dictionaries require the explicit
    trust_npy=True option because NumPy object files contain Python pickles.
    Only enable it for files from a trusted source.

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
    categories = ["beaches", "cities", "forests", "highways", "mountains", "offices"]
    stats = ["orientation", "horver", "length", "curvature", "junctions"]
    features = [
        "sumOrientationHistogram", "sumHorVerHistogram", "sumLengthHistogram",
        "sumCurvatureHistogram", "junctionTypeHistogram", "junctionAngleHistogram",
    ]
    folder = Path(data_dir)
    drawings, tables = [], []
    for category in categories:
        mat_file = folder / f"{category}_vecLD.mat"
        npy_file = folder / f"vecLD_{category}.npy"
        if mat_file.exists() or not npy_file.exists():
            scenes = load_drawings(mat_file)
        else:
            if not trust_npy:
                raise ValueError(f"Only load {npy_file} with trust_npy=True if you trust its source")
            scenes = np.load(npy_file, allow_pickle=True).reshape(-1)

        for scene in scenes:
            computeContourProperties(scene)
            drawing, _, _, names = getContourPropertiesStats(scene, whichStats=stats)
            table = allLDHistogramsToTable(drawing, features, names)
            table.insert(0, "ImageName", np.asarray(scene["originalImage"]).item())
            tables.append(table)
            drawings.append(drawing)

    results = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    results.to_csv(csvFileName, index=False)
    return results, drawings
