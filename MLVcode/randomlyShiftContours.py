import numpy as np

from MLVcode.computeLength import _contours, _new_drawing, _image_size


def randomlyShiftContours(vecLD, maxShift=None, *, rng=None):
    """
    Randomly shifts the contours within a vectorized line drawing.

    This function applies a random shift to each contour within a vectorized line drawing. 
    The shift is bounded by a maximum shift value, which can be specified either as a scalar 
    (applied to both x and y directions) or as a two-element vector specifying separate 
    maximum shifts for the x and y directions.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing to be modified.
        maxShift (int or tuple of int): A scalar specifying the maximum number of pixels 
                                        used for the shift in both x and y directions, 
                                        or a two-element tuple specifying the maximum 
                                        shift in the x and y directions, respectively.

        rng (optional): NumPy Generator. Defaults to the global NumPy RNG.
        Coordinates follow the MATLAB image bounds [1, width] and [1, height].

    Returns:
        LineDrawingStructure: A new vectorized line drawing with the shifted contours.

    Usage:
        shiftedLD = randomlyShiftContours(vecLD, maxShift)
        shiftedLD = randomlyShiftContours(vecLD, (maxShiftX, maxShiftY))

    References:
        - Walther, D. B., & Shen, D. (2014). Nonaccidental properties underlie 
          human categorization of complex natural scenes. Psychological Science, 
          25(4), 851-860. https://doi.org/10.1177/0956797613512662
        - Choo, H., & Walther, D. B. (2016). Contour junctions underlie neural 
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
    size = _image_size(vecLD)
    limit = size if maxShift is None else np.asarray(maxShift, dtype=float).ravel()
    if limit.size == 1:
        limit = np.repeat(limit, 2)
    if limit.size != 2 or not np.all(np.isfinite(limit)) or np.any(limit < 0):
        raise ValueError("maxShift must be one or two finite nonnegative numbers")

    # MATLAB vector coordinates range from 1 through width/height inclusive.
    integers = np.random.randint if rng is None else rng.integers
    result = []
    for lines in _contours(vecLD):
        if not len(lines):
            result.append(lines)
            continue
        xy = lines.reshape(-1, 2)
        lo = np.ceil(np.maximum(1 - xy.min(axis=0), -limit)).astype(int)
        hi = np.floor(np.minimum(size - xy.max(axis=0), limit)).astype(int)
        if np.any(lo > hi):
            raise ValueError("No allowed integer shift keeps this contour in the image")
        delta = integers(lo, hi + 1)
        result.append((xy + delta).reshape(-1, 4))
    return _new_drawing(vecLD, result)
