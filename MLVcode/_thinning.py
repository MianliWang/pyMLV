"""Directional binary thinning for the cross-language medial-axis pipeline.

Haralick & Shapiro, Computer and Robot Vision, Vol. I (1992), pp. 170–171.
Each pass removes the centers matching one oriented hit-or-miss template.
The order below matches the R2025b skel probes on synthetic masks.
"""

import numpy as np


# Eight neighbors in clockwise order. Each pair lists the directions that
# must be present, then those that must be absent. The rest are unconstrained.
N, NE, E, SE, S, SW, W, NW = range(8)
_PASSES = (
    ((NW, N, NE), (SE, S, SW)),
    ((N, E), (S, SW, W)),
    ((SW, W, NW), (NE, E, SE)),
    ((W, N), (E, SE, S)),
    ((NE, E, SE), (SW, W, NW)),
    ((S, W), (N, NE, E)),
    ((SE, S, SW), (NW, N, NE)),
    ((E, S), (W, NW, N)),
)


def thin(mask, method="portable"):
    """Thin nonzero foreground with zero padding, preserving the input."""
    image = np.asarray(mask, dtype=bool)
    if image.ndim != 2 or not image.size:
        raise ValueError("Expected a nonempty two-dimensional mask")
    if method not in ("portable", "matlab"):
        raise ValueError("Unknown thinning method")

    padded = np.pad(image, 1)
    center = padded[1:-1, 1:-1]
    # Keep views into padded so each direction sees the preceding deletions.
    neighbors = (padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:],
                 padded[2:, 2:], padded[2:, 1:-1], padded[2:, :-2],
                 padded[1:-1, :-2], padded[:-2, :-2])
    remove = np.empty_like(image)
    while True:
        changed = False
        for occupied, vacant in _PASSES:
            remove[:] = center
            for direction in occupied:
                remove &= neighbors[direction]
            for direction in vacant:
                remove &= ~neighbors[direction]
            if remove.any():
                center[remove] = False
                changed = True
        if not changed:
            return center.copy()
