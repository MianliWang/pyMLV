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
    if not np.isscalar(radius) or not np.isrealobj(radius) or not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    r2 = float(radius) * float(radius)
    if r2 == 0:
        return _new_drawing(vecLD, [])
    boundary_tol = 8 * np.spacing(r2)
    result = []
    for lines in _contours(vecLD):
        current = []
        for row in lines:
            a, b = row[:2], row[2:]
            d = b - a
            dd = d[0] * d[0] + d[1] * d[1]
            if dd == 0:
                continue
            p, q = a - center, b - center
            da = p[0] * p[0] + p[1] * p[1] - r2
            db = q[0] * q[0] + q[1] * q[1] - r2
            outside_a, outside_b = da > boundary_tol, db > boundary_tol
            # Join only at an original, visible vertex. Check before skipping
            # invisible segments, which may lead back to the same boundary.
            if current and (outside_a or not np.array_equal(current[-1][2:], a)):
                result.append(current)
                current = []
            if outside_a or outside_b:
                # An endpoint on the circle facing out has no visible length.
                if ((da >= -boundary_tol and p[0] * d[0] + p[1] * d[1] >= 0)
                        or (db >= -boundary_tol and q[0] * d[0] + q[1] * d[1] <= 0)):
                    continue
                # Avoid a rounded unit vector turning a tangent into a chord.
                cross = p[0] * d[1] - p[1] * d[0]
                disc = r2 * dd - cross * cross
                if disc <= 8 * np.spacing(r2 * dd):
                    continue
                foot = center + (cross / dd) * np.array([d[1], -d[0]])
                half = (np.sqrt(disc) / dd) * d
                if outside_a:
                    a = foot - half
                if outside_b:
                    b = foot + half
            current.append(np.concatenate([a, b]))
            if outside_b:
                result.append(current)
                current = []
        if current:
            result.append(current)
    return _new_drawing(vecLD, result)
