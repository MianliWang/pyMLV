import numpy as np


def recursive_classes(j, merge_matrix, is_junction_available):
    """Compatibility helper for callers with an existing pair matrix."""
    component = []
    pending = [j]
    while pending:
        current = pending.pop()
        if not is_junction_available[current]:
            continue
        is_junction_available[current] = False
        component.append(current)
        adjacent = merge_matrix[current, :] | merge_matrix[:, current]
        pending.extend(np.flatnonzero(adjacent)[::-1])
        merge_matrix[current, :] = False
        merge_matrix[:, current] = False
    return component, merge_matrix, is_junction_available


def cleanupJunctions(junctions, thresh=2):
    """
    Cleans up junctions by merging junctions that are within `thresh` pixels of each other.

    Parameters:
        junctions (list of dicts): Junctions as computed by detectJunctions, where each junction is a dictionary
                                   containing 'position', 'contourIDs', and 'segmentIDs' fields.
        thresh (float): The threshold for merging junctions, in pixels. Default value is 2.

    Returns:
        list of dicts: Cleaned up and merged junctions.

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
    if len(junctions) < 2:
        return list(junctions)

    # Discover undirected connected components, including links back
    # to earlier detections. The queue keeps long chains off the call stack.
    positions = np.asarray([j["position"] for j in junctions], dtype=float)
    unvisited = np.ones(len(junctions), dtype=bool)
    isolated = []
    merged = []
    for seed in range(len(junctions)):
        if not unvisited[seed]:
            continue
        unvisited[seed] = False
        component = [seed]
        for current in component:
            delta = positions - positions[current]
            near = delta[:, 0] ** 2 + delta[:, 1] ** 2 <= thresh ** 2
            neighbors = np.flatnonzero(unvisited & near)
            unvisited[neighbors] = False
            component.extend(neighbors.tolist())
        if len(component) == 1:
            isolated.append(junctions[seed])
            continue

        # Keep the first occurrence of each (contour, segment) pair.
        pairs = dict.fromkeys(
            pair for i in component
            for pair in zip(junctions[i]["contourIDs"], junctions[i]["segmentIDs"])
        )
        merged.append({
            "position": positions[component].mean(axis=0).tolist(),
            "contourIDs": [c for c, s in pairs],
            "segmentIDs": [s for c, s in pairs],
        })
    return isolated + merged
