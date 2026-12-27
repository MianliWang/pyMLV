import numpy as np

from MLVcode.traceSkeleton import traceSkeleton
from MLVcode.computeMATpropertyPerBranch import computeMATpropertyPerBranch


def computeMATproperty(MAT, prop, skeletalBranches=None, K=5):
    """
    Computes Medial Axis-based properties for an image.

    Parameters:
    - MAT: Medial axis transform object.
    - property (str): A string signaling the property that should be computed, one of: 'parallelism', 'separation', 'taper', 'mirror'.
    - skeletalBranches: The medial axis skeleton. If this argument is
                        omitted, skeletalBranches are computed using traceSkeleton.
                        Default is None.
    - K (int): The length of the window on the skeletal branch for computing
               the property. Default is 5.

    Returns:
    - skeletonImageWithRating: The image of the medial axis skeleton with
                               the ratings specified by property encoded in the image pixels.
    - skeletalBranches: The individual branches with their rating scores.

    Note:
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
    if prop.lower() not in ("parallelism", "separation", "taper", "mirror"):
        raise ValueError(f"Unknown property: {prop}")
    if skeletalBranches is None:
        skeletalBranches = traceSkeleton(MAT)
    ratings = np.zeros(np.shape(MAT["skeleton"]))
    for branch in skeletalBranches:
        scores = computeMATpropertyPerBranch(branch, prop, K)
        branch[prop] = scores
        ratings[np.ravel(branch["X"]), np.ravel(branch["Y"])] = scores
    return ratings, skeletalBranches
