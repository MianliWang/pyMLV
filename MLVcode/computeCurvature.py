import math

import numpy as np

from MLVcode.computeLength import _assign_lengths, _contours
from MLVcode.computeOrientation import _orientations


def _short_step_turn(a, b):
    """Unsigned angle in degrees, without subtracting two rounded directions."""
    # Scale each vector by a power of two to keep products in range.
    uv = np.array([a[2:] - a[:2], b[2:] - b[:2]])
    _, exponent = np.frexp(np.max(np.abs(uv), axis=1, keepdims=True))
    u, v = np.ldexp(uv, -exponent)
    cross = abs(float(u[0] * v[1] - u[1] * v[0]))
    dot = float(u[0] * v[0] + u[1] * v[1])
    # Evaluate atan2(cross, dot) in the same order as computeCurvature.m.
    # After four half-angle reductions, x <= tan(pi/64) < 0.05.
    # The first omitted term bounds the atan series error by x**15 / 15.
    if cross == abs(dot):
        angle = 45.0
    else:
        x = min(cross, abs(dot)) / max(cross, abs(dot))
        for _ in range(4):
            x /= 1.0 + math.sqrt(1.0 + x * x)
        term = total = x
        factor = -x * x
        for n in range(3, 14, 2):
            term *= factor
            total += term / n
        angle = total * (16.0 * 180.0 / math.pi)
        if cross > abs(dot):
            angle = 90.0 - angle
    return 180.0 - angle if dot < 0 else angle


def _assign_curvatures(vecLD, contours):
    curvatures = []
    for lines, lengths, angles in zip(contours, vecLD["lengths"][0], vecLD["orientations"]):
        # A repeated vertex has no direction. Retain its index with zero
        # weight, using only nonzero steps to compute adjacent turns.
        valid = np.flatnonzero(lengths > 0)
        values = np.zeros_like(lengths)
        if len(valid) > 1:
            gaps = np.abs(np.diff(angles[valid]))
            turns = np.minimum(gaps, 360 - gaps)
            # Below 1/65536 pixel the divisor amplifies angle roundoff by
            # more than 65536. Preserve each positive length and its turn.
            short = lengths[valid] < 2.0**-16
            short[-2] |= short[-1]
            for k in np.flatnonzero(short[:-1]):
                turns[k] = _short_step_turn(lines[valid[k]], lines[valid[k + 1]])
            # The final segment uses the previous turn and its own length.
            values[valid] = np.append(turns, turns[-1]) / lengths[valid]
        curvatures.append(values)
    vecLD["curvatures"] = curvatures


def computeCurvature(vecLD):
    """
    Computes curvature for the contours in the vectorized line drawing vecLD.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.

    Returns:
        LineDrawingStructure: A vector LD of structs with curvature information added.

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
    contours = _contours(vecLD)
    _assign_lengths(vecLD, contours)
    vecLD["orientations"] = _orientations(contours)
    _assign_curvatures(vecLD, contours)
    return vecLD
