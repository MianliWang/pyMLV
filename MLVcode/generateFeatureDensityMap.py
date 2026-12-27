import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from MLVcode.computeColorIndex import _segment_values
from MLVcode.renderLinedrawing import _size


def _junction_points(junctions):
    """Normalize Python dictionaries and scipy.io.loadmat records."""
    if isinstance(junctions, dict):
        junctions = [junctions]
    elif isinstance(junctions, np.ndarray):
        junctions = junctions.ravel()
    kinds, positions = [], []
    for item in junctions:
        kinds.extend(np.asarray(item["type"]).reshape(-1).tolist())
        positions.extend(np.asarray(item["position"], dtype=float).reshape(-1, 2))
    points = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(kinds) != len(points) or not np.all(np.isfinite(points)):
        raise ValueError("Each junction must have a type and a finite position")
    return np.asarray(kinds, dtype=str), points


def _mat_samples(vecLD, name):
    x, y, scores = (np.asarray(vecLD[name + key], dtype=float).ravel()
                    for key in ("_allX", "_allY", "_allScores"))
    if not len(x) == len(y) == len(scores):
        raise ValueError("Expected one x and y coordinate per MAT score")
    if not np.all(np.isfinite([x, y])) or np.any(x != np.floor(x)) or np.any(y != np.floor(y)):
        raise ValueError("Expected finite integer MAT pixel coordinates")
    return x.astype(int), y.astype(int), scores


def generateFeatureDensityMap(vecLD, property, smoothingSigma=0, junctionTypes=None):
    """
    Generates a feature density map (FDM) for a specified contour property in a vectorized line drawing.
    Optionally applies Gaussian smoothing to the density map.

    This function creates a density map based on the specified contour property present in the vectorized
    line drawing. If smoothing is requested, it applies a 2D Gaussian smoothing operation with the specified
    standard deviation. Coordinates use zero-based x and y. The image shape follows
    [height, width], reversing the two entries of vecLD["imsize"].

    Args:
        vecLD (dict): The vectorized line drawing data structure with the contour property already computed.
        property (str): The name of the contour property for which the FDM is generated. Valid options include
                        'length', 'curvature', 'orientation', 'junctions', 'mirror', 'parallelism', 'separation'.
        smoothingSigma (float, optional): The standard deviation of the 2D Gaussian smoothing kernel, in pixels.
                                          Default is 0, indicating no smoothing.
        junctionTypes (list of str, optional): Only relevant when `property` is 'junctions'. Specifies the types
                                               of junctions to consider. Default is None, which considers all junctions.

    Returns:
        numpy.ndarray: The feature density map (FDM) with the same size as the original image. The FDM is generated
                       using raw feature values without any normalization applied.

    Notes:
    - For properties like 'junctions', 'mirror', 'parallelism', 'separation', additional considerations might
      be necessary to accurately generate the density map.
    - The user may want to normalize the resulting FDM to sum to 1 (as a probability distribution) or to have
      0 mean and unit standard deviation for further analysis.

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
    name = property.lower()
    size = vecLD["imsize"] if "imsize" in vecLD else (vecLD["width"], vecLD["height"])
    width, height = np.rint(_size(size)).astype(int)
    if width < 1 or height < 1:
        raise ValueError("Image size must round to at least one pixel per dimension")
    if not np.isfinite(smoothingSigma) or smoothingSigma < 0:
        raise ValueError("smoothingSigma must be finite and nonnegative")

    def smooth(values):
        if not smoothingSigma:
            return values
        # MATLAB imgaussfilt uses replicated padding and a 2-sigma radius.
        return gaussian_filter(values, smoothingSigma, mode="nearest",
                               radius=int(np.ceil(2 * smoothingSigma)))

    if name in ("orientation", "curvature", "length"):
        contours, rows = _segment_values(vecLD, name)
        # Draw labels once. Later segments replace earlier ones at a crossing.
        image = Image.new("I", (width, height), color=0)
        pen = ImageDraw.Draw(image)
        index = 0
        for lines in contours:
            for line in np.rint(lines).astype(int):
                index += 1
                pen.line(line.tolist(), fill=index)
        labels = np.asarray(image)
        values = np.concatenate([np.zeros(1), *rows])
        if name == "orientation":
            # Axial orientations wrap at 180 degrees. Average vectors whose
            # angles are doubled, excluding pixels without a segment.
            angles = np.deg2rad(2 * (values % 180))
            x, y = np.cos(angles), np.sin(angles)
            x[0] = y[0] = 0
            x[np.abs(x) < 1e-15] = 0
            y[np.abs(y) < 1e-15] = 0
            angle = np.rad2deg(np.arctan2(smooth(y[labels]), smooth(x[labels]))) / 2
            return (angle % 180).astype(np.float32) % 180
        density = values[labels]
    elif name == "junctions":
        kinds, points = _junction_points(vecLD.get("junctions", []))
        if junctionTypes is not None and np.size(junctionTypes):
            points = points[np.isin(kinds, np.asarray(junctionTypes).reshape(-1))]
        x, y = np.clip(np.rint(points), 0, [width - 1, height - 1]).astype(int).T
        density = np.zeros((height, width))
        density[y, x] = 1
    elif name in ("mirror", "parallelism", "separation", "taper"):
        x, y, scores = _mat_samples(vecLD, name)
        if np.any((x < 0) | (y < 0) | (x >= width) | (y >= height)):
            raise ValueError("MAT coordinates fall outside the image")
        density = np.zeros((height, width))
        density[y, x] = scores
    else:
        raise ValueError(f"Unknown property: {property}")
    return smooth(density).astype(np.float32)
