from MLVcode.traceSkeleton import traceSkeleton
from MLVcode.computeMATproperty import computeMATproperty
from MLVcode.mapMATtoContour import mapMATtoContour


def computeAllMATproperties(MAT, imgLD, prop=None):
    """
    Computes all medial axis-based properties for a line drawing image
    given its medial axis representation.

    Parameters:
    - MAT: Medial axis transform of the line drawing.
    - imgLD: The line drawing image as an array.
    - properties (list of str, optional): The type of property that the user wants to look at.
      Options include:
      1. 'parallelism'
      2. 'separation'
      3. 'mirror'
      4. 'taper'
      If properties are given empty or None, the code produces three properties
      ('parallelism', 'separation', 'mirror') by default.

    Returns:
    - MATcontourImages: The contour images rated by the specific set of properties.
    - MATskeletonImages: The medial axis transform images rated by the specific set of properties.
    - skeletalBranches: The set of skeletal branches traced from the medial axis transform.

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
    branches = traceSkeleton(MAT)
    if prop is None or len(prop) == 0:
        prop = ["parallelism", "separation", "mirror"]
    elif isinstance(prop, str):
        prop = [prop]
    contour_images, skeleton_images = {}, {}
    for name in prop:
        ratings, branches = computeMATproperty(MAT, name, branches)
        skeleton_images[name] = ratings
        contour_images[name] = mapMATtoContour(branches, imgLD, ratings)
    return contour_images, skeleton_images, branches
