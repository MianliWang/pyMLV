import numpy as np

from MLVcode.computeLength import _contours
from MLVcode.renderLinedrawing import _rasterize, _size


def MATpropertiesToContours(vecLD, MATpropertyImage, property):
    """
    Maps the MAT properties from the MATpropertyImage back onto the contours
    given by vecLD and stores the results for each contour in the vecLD data structure.

    Args:
        vecLD (dict): The vectorized line drawings data structure.
        MATpropertyImage (numpy.ndarray): Image with the MAT properties.
        property (str): Name of the property, which will be used to name the field inside vecLD.

    Returns:
        dict: The updated vecLD data structure with MAT properties mapped to each contour.
    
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
    ratings = np.asarray(MATpropertyImage, dtype=float)
    if ratings.ndim != 2 or not ratings.size:
        raise ValueError("MATpropertyImage must be a nonempty 2-D array")
    source = _size(vecLD["imsize"])
    target = np.array(ratings.shape[::-1])
    contours = _contours(vecLD)
    means = np.full(len(contours), np.nan)
    values, xs, ys, scores = [], [], [], []
    for c, segments in enumerate(contours):
        mask = _rasterize([segments], source, target)
        # Match MATLAB find order (columns first), retaining zero-based x/y.
        x, y = np.nonzero(~mask.T)
        samples = ratings[y, x]
        valid = (samples != 0) & np.isfinite(samples)
        if np.any(valid):
            means[c] = np.mean(samples[valid])
        samples[~valid] = np.nan
        values.append(samples)
        xs.append(x[valid])
        ys.append(y[valid])
        scores.append(samples[valid])

    vecLD[property] = values
    vecLD[property + "Means"] = means
    vecLD[property + "_allX"] = np.concatenate(xs) if xs else np.empty(0, dtype=int)
    vecLD[property + "_allY"] = np.concatenate(ys) if ys else np.empty(0, dtype=int)
    vecLD[property + "_allScores"] = np.concatenate(scores) if scores else np.empty(0)
    return vecLD
