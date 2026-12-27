import numpy as np

from MLVcode.getCurvatureStats import getCurvatureStats
from MLVcode.getHorizontalVerticalStats import getHorizontalVerticalStats
from MLVcode.getJunctionStats import getJunctionStats
from MLVcode.getLengthStats import getLengthStats
from MLVcode.getOrientationStats import getOrientationStats


def getContourPropertiesStats(vecLD, minmaxLen=None, whichStats=None,
                              minmaxCurv=None, junctionTypes=None):
    """
    Return the updated drawing and parallel lists of histograms, bins and names.

    whichStats is a string or a sequence of 'orientation', 'horver', 'length',
    'curvature', 'junctions'. The default includes all except 'horver'. The
    'junctions' request supplies two entries, 'juncType' and 'juncAngle'.
    Optional minmaxLen and minmaxCurv give bounds for the logarithmic bins.
    Both the original Python (minmaxLen, whichStats) positional order and
    MATLAB (whichStats, minmaxLen) order are accepted for named properties.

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
    if minmaxLen is not None and np.size(minmaxLen):
        if isinstance(np.asarray(minmaxLen).flat[0], str):
            whichStats, minmaxLen = minmaxLen, whichStats
    if whichStats is None:
        whichStats = ["orientation", "length", "curvature", "junctions"]
    if junctionTypes is not None and np.size(junctionTypes) == 0:
        junctionTypes = None

    histograms, bins, names = [], [], []
    for stat in np.asarray(whichStats).reshape(-1):
        key = stat.lower()
        if key == "orientation":
            result = getOrientationStats(vecLD)
        elif key == "horver":
            result = getHorizontalVerticalStats(vecLD)
        elif key == "length":
            result = getLengthStats(vecLD, minmaxLength=minmaxLen)
        elif key == "curvature":
            result = getCurvatureStats(vecLD, minmaxCurvature=minmaxCurv)
        elif key == "junctions":
            _, counts, centers, labels = getJunctionStats(vecLD, junctionTypes=junctionTypes)
            histograms.extend(counts)
            bins.extend(centers)
            names.extend(labels)
            continue
        else:
            raise ValueError(f"Unknown property: {stat}")

        _, counts, centers, label = result
        histograms.append(counts)
        bins.append(centers)
        names.append(label)
    return vecLD, histograms, bins, names
