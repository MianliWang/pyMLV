import numpy as np

from MLVcode.computeLength import _contours, _new_drawing, _image_size


def rotateLinedrawing(vecLD, angle):
    """
    Rotates the contours in a vectorized line drawing by a specified angle.

    This function applies a rotation transformation to all contours in a vectorized 
    line drawing. The rotation is performed based on a given angle in degrees.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        angle (float): The rotation angle in degrees. Range: 0 - 360.

    Returns:
        LineDrawingStructure: The rotated vectorized line drawing with transformed contours.

    References:
    This procedure was used in the following study:
    Choo, H., & Walther, D. B. (2016). Contour junctions underlie neural 
    representations of scene categories in high-level human visual cortex. 
    Neuroimage, 135, 32-44. https://doi.org/10.1016/j.neuroimage.2016.04.021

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
    center = _image_size(vecLD) / 2
    if not np.isscalar(angle) or not np.isfinite(angle):
        raise ValueError("angle must be a finite scalar")
    degrees = float(angle) % 360
    if degrees % 90 == 0:
        # Make quarter turns exact, without rounding arbitrary rotations.
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(degrees // 90)]
    else:
        c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    transform = np.array([[c, s], [-s, c]])
    result = []
    for lines in _contours(vecLD):
        xy = lines.reshape(-1, 2) - center
        result.append((xy @ transform + center).reshape(-1, 4))
    return _new_drawing(vecLD, result)
