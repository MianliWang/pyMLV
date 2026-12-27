import numpy as np

from MLVcode.computeLength import _contours, _new_drawing, _image_size


def applyCircularAperture(vecLD, radius=None):
    """
    Clips the contours in a vectorized line drawing at a circular aperture centered at the drawing's center.

    This function applies a circular aperture to a vectorized line drawing, effectively clipping 
    the contours to fit within the specified circular area. The aperture is centered at the center 
    of the line drawing.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        radius (float, optional): The radius of the circular aperture. If not specified, the default 
        is half the minimum dimension of vecLD's image size (min(vecLD.imsize) / 2).

    Returns:
        LineDrawingStructure: The vectorized line drawing with contours clipped to the circular aperture.

    References:
    This procedure was used in the following study:
    Choo, H., & Walther, D. B. (2016). Contour junctions underlie neural representations of scene 
    categories in high-level human visual cortex. Neuroimage, 135, 32-44. 
    https://doi.org/10.1016/j.neuroimage.2016.04.021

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
    size = _image_size(vecLD)
    center = size / 2
    if radius is None:
        radius = size.min() / 2
    if not np.isscalar(radius) or not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    result = []
    for lines in _contours(vecLD):
        current = []
        for row in lines:
            a, b = row[:2], row[2:]
            length = np.hypot(*(b - a))
            if not length:
                continue
            # Project the center onto the infinite line. Intersect the
            # chord with the segment even when both endpoints lie outside.
            unit = (b - a) / length
            offset = center - a
            across = abs(offset[0] * unit[1] - offset[1] * unit[0])
            if across >= radius:
                continue
            along = offset @ unit
            half = np.sqrt((radius - across) * (radius + across))
            start, end = max(0, along - half), min(length, along + half)
            if end - start <= 8 * np.spacing(max(1.0, length)):
                continue
            first = a if np.hypot(*(a - center)) <= radius else a + start * unit
            last = b if np.hypot(*(b - center)) <= radius else a + end * unit
            if current and not np.array_equal(current[-1][2:], first):
                result.append(current)
                current = []
            current.append(np.concatenate([first, last]))
        if current:
            result.append(current)
    return _new_drawing(vecLD, result)
