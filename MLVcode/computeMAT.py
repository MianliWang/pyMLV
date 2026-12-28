import numpy as np
from scipy.io import savemat

from MLVcode.extract2DSkeletonFromBinaryImage import extract2DSkeletonFromBinaryImage


def computeMAT(imgLD, threshold_angle=None, *, save_path=None, mode="python"):
    """
    Extracts the Medial Axis Transform from a given line drawing image (imgLD) and returns its distance map,
    its average out flux (AOF) map, and the skeleton.

    Args:
        imgLD (ndarray): Grayscale, RGB or RGBA image with black lines.
        threshold_angle (float, optional): Threshold on the object angle in degrees. The default flux threshold is 0.3 (about 28 degrees).
        save_path (optional): Write the output MAT-file only when a path is supplied.
        mode: "python" keeps Zhang-Suen thinning. "portable" uses the
            cross-language thinning rule and single-precision distance map.

    Returns:
        tuple: (mat, flux, skeleton, distances). The mat dictionary contains
            - 'skeleton' (ndarray): A binary image the same size as imgLD. 1s represent where the skeleton appears.
            - 'distance_map' (ndarray): A distance-transformed image of the same size as imgLD.
            - 'AOF' (ndarray): Average outward flux image computed from the distance transform.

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
    image = np.asarray(imgLD)
    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        image = np.any(image[:, :, :3] != 0, axis=2)
    if threshold_angle is None:
        threshold = 0.3
    else:
        if not 0 <= threshold_angle <= 90:
            raise ValueError("threshold_angle must be between 0 and 90 degrees")
        threshold = 2 / np.pi * np.sin(np.deg2rad(threshold_angle))
    flux, skeleton, distances, _ = extract2DSkeletonFromBinaryImage(image, threshold, mode=mode)
    mat = {"skeleton": skeleton, "distance_map": distances, "AOF": flux}
    if save_path is not None:
        savemat(save_path, mat)
    return mat, flux, skeleton, distances
