import numpy as np

from MLVcode.bwdist import bwdist
from MLVcode.getOuterBoundary import getOuterBoundary


def computeGradientVectorField(binaryImage):
    """
    Return the signed distance and nearest-boundary indices of a drawing.

    A zero pixel represents a contour. The input is left unchanged.
    The returned indices are zero-based and use NumPy row-major order.
    Where no target exists, distance is infinite and the index is -1.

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
    image = np.asarray(binaryImage, dtype=bool)
    _, boundary = getOuterBoundary(image, 0)
    outside, outside_idx = bwdist(~image)
    inside, inside_idx = bwdist(image | boundary)
    # Boundary pixels have distance zero in both fields. Their nearest
    # pixel in the first field is the boundary point itself.
    indices = np.where(inside > 0, inside_idx, outside_idx)
    return outside - inside, indices
