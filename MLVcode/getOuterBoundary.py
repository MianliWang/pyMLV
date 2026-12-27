import numpy as np
from scipy.ndimage import convolve


def getOuterBoundary(binaryImage, background):
    """
    Extracts the outer boundary coordinates from a binary image.

    This function traverses a binary image and identifies the outer boundary points 
    using an 8-neighborhood approach. It checks if each pixel is an outer border point 
    relative to the specified background value.

    Args:
        binaryImage (numpy.ndarray): A binary image where the objects are marked 
        with 1's (or any non-background value) and the background is marked with 
        the specified background value.
        background (int or float): The value representing the background in the binary image.

    Returns:
        tuple: A tuple (result, result2) where:
            result (numpy.ndarray): An array of shape (number of boundary points, 2), 
            containing the coordinates of the boundary points.
            result2 (numpy.ndarray): A binary image of the same size as binaryImage, 
            with 1's marking the boundary points and 0's elsewhere.

    Notes:
    - Each interior background pixel must have neighbours of both classes.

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
    image = np.asarray(binaryImage)
    if image.ndim != 2:
        raise ValueError("getOuterBoundary expects a 2-D mask")
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    count = convolve((image > background).astype(np.uint8), kernel, mode="constant")
    boundary = (image == background) & (count > 0) & (count < 8)
    # Exclude the frame, as in the reference loop over 2:m-1, 2:n-1.
    boundary[:1, :] = boundary[-1:, :] = False
    boundary[:, :1] = boundary[:, -1:] = False
    return np.argwhere(boundary), boundary
