import numpy as np


def _paths(skeleton):
    """Yield maximal chains, then closed loops. Visit each edge exactly once."""
    graph = {pixel: set() for pixel in zip(*np.nonzero(skeleton))}
    for (r, c), neighbors in graph.items():
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            other = r + dr, c + dc
            if other not in graph:
                continue
            # A diagonal across a right angle would create a false junction.
            if dr and dc and ((r + dr, c) in graph or (r, c + dc) in graph):
                continue
            neighbors.add(other)
            graph[other].add((r, c))

    ends = [point for point in graph if len(graph[point]) != 2]
    stops = set(ends)
    for start in ends:
        if not graph[start]:
            yield [start]

    # Nodes retain their original junction status as we remove edges.
    for start in ends + list(graph):
        while graph[start]:
            point = start
            path = [point]
            while graph[point]:
                neighbor = min(graph[point])
                graph[point].remove(neighbor)
                graph[neighbor].remove(point)
                path.append(neighbor)
                point = neighbor
                if point in stops:
                    break
            yield path


def traceSkeleton(MAT):
    """
    Traces all branches of the Medial Axis Transform (MAT) data structure.

    Parameters:
    - MAT: The given MAT data structure.

    Returns:
    - allBranches: A list of dictionaries, one per connected chain.
                   X and Y are zero-based row and column indices, respectively.
                   Each branch also stores the
                   Radius value (radius function) and the average outward flux value (AOF)
                   along each branch.

    Unlike MATLAB edgelink, this tracer keeps short branches and isolated pixels.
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
    skeleton = np.asarray(MAT["skeleton"], dtype=bool)
    distances = np.asarray(MAT["distance_map"])
    flux = np.asarray(MAT["AOF"])
    if skeleton.ndim != 2 or skeleton.shape != distances.shape or skeleton.shape != flux.shape:
        raise ValueError("skeleton, distance_map and AOF must have matching 2-D shapes")
    branches = []
    for path in _paths(skeleton):
        x, y = np.asarray(path).T
        radius, aof = distances[x, y], flux[x, y]
        branches.append({"X": x, "Y": y, "Radius": radius, "AOF": aof,
                         "R": radius, "F": aof})
    return branches
