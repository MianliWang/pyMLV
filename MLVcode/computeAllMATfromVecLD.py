from MLVcode.renderLinedrawing import renderLinedrawing
from MLVcode.computeMAT import computeMAT
from MLVcode.computeAllMATproperties import computeAllMATproperties
from MLVcode.MATpropertiesToContours import MATpropertiesToContours
from MLVcode.getMATpropertyStats import getMATpropertyStats


def computeAllMATfromVecLD(vecLD, *, mode="python"):
    """
    Computes the medial axis properties for a line drawing structure.

    Parameters:
    - vecLD: The vectorized line drawing structure or a list of such structures.
             This drawing will be rendered into an image to compute the medial axis properties.
    - mode: "python" (default) or "portable" for one-based rasterization,
            medial axis extraction and projection of scores onto contours.

    Returns:
    - vecLD: The line drawing structure(s) with the medial axis properties added.
    - MAT: The medial axis. In case of multiple vecLD as input, this will be a list of MATs.
    - MATskel: The MAT skeleton image(s) with ratings.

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
    if isinstance(vecLD, (list, tuple)):
        drawings, transforms, skeletons = [], [], []
        for drawing in vecLD:
            result, mat, ratings = computeAllMATfromVecLD(drawing, mode=mode)
            drawings.append(result)
            transforms.append(mat)
            skeletons.append(ratings)
        return drawings, transforms, skeletons

    image = renderLinedrawing(vecLD, mode=mode)
    mat, _, _, _ = computeMAT(image, mode=mode)
    contours, skeletons, _ = computeAllMATproperties(mat, image)
    for name, scores in contours.items():
        vecLD = MATpropertiesToContours(vecLD, scores, name, mode=mode)
        vecLD, _, _, _ = getMATpropertyStats(vecLD, name)
    return vecLD, mat, skeletons
