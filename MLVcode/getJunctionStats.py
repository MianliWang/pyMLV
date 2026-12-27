import numpy as np

from MLVcode._histograms import bin_count, center_counts, contour_lengths, normalize
from MLVcode.computeJunctions import computeJunctions


def getJunctionStats(vecLD, numAngleBins=8, junctionTypes=None):
    """
    Count junctions by type and minimum angle (0 to 120 degrees).

    The type filter affects only the type histogram. Each selected junction
    contributes one global count and one count per participating contour ID.
    Python junctions have zero-based IDs. After simplify_cells=True, refresh
    MATLAB junctions with computeJunctions before calling this function.

    Return vecLD, [type counts, angle counts], their respective bins and
    the names ['juncType', 'juncAngle'].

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
    count = bin_count(numAngleBins)
    if junctionTypes is None:
        junctionTypes = ["T", "Y", "X", "Arrow", "Star"]
    else:
        junctionTypes = np.asarray(junctionTypes).reshape(-1).tolist()
    # Raw MATLAB structures retain one-based IDs. Recompute rather than
    # guessing the index convention from the minimum contour ID.
    cached = vecLD.get("junctions")
    if cached is None or (isinstance(cached, np.ndarray) and cached.dtype.names):
        computeJunctions(vecLD)
    junctions = vecLD["junctions"]
    if isinstance(junctions, dict):
        junctions = [junctions]
    if isinstance(junctions, np.ndarray):
        junctions = junctions.reshape(-1)

    n = int(np.asarray(vecLD["numContours"]).item())
    lengths = contour_lengths(vecLD) if len(junctions) else np.zeros(n)
    types = np.zeros(len(junctionTypes))
    rows = np.zeros((n, len(junctionTypes)))
    angles = []
    for junction in junctions:
        angles.append(np.asarray(junction["minAngle"]).item())
        kind = np.asarray(junction["type"]).item()
        if kind not in junctionTypes:
            continue
        column = junctionTypes.index(kind)
        ids = np.asarray(junction["contourIDs"]).reshape(-1)
        indices = ids.astype(np.intp)
        if np.any(ids != indices):
            raise ValueError("Junction contour IDs must be integers")
        if np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("Junction contour ID outside the drawing")
        types[column] += 1
        np.add.at(rows[:, column], indices, 1)

    edges = np.linspace(0, 120, count + 1)
    bins = (edges[:-1] + edges[1:]) / 2
    # Match the MATLAB midpoint policy. Allow 1e-12 degrees for roundoff
    # in coordinates and both directions, leaving measured rays unchanged.
    tie_tolerance = 1e-12
    angle_hist = center_counts(np.asarray(angles, dtype=float) - tie_tolerance, edges)
    vecLD["junctionContourHistograms"] = rows
    vecLD["normJunctionContourHistograms"] = normalize(rows, lengths[:, None])
    vecLD["normJuctionContourHistograms"] = vecLD["normJunctionContourHistograms"]
    vecLD["junctionTypeBins"] = junctionTypes
    vecLD["junctionTypeHistogram"] = types
    vecLD["normJunctionTypeHistogram"] = normalize(types, lengths.sum())
    vecLD["junctionAngleBins"] = bins
    vecLD["junctionAngleHistogram"] = angle_hist
    vecLD["normJunctionAngleHistogram"] = normalize(angle_hist, lengths.sum())
    return vecLD, [types, angle_hist], [junctionTypes, bins], ["juncType", "juncAngle"]
