from MLVcode.computeCurvature import _assign_curvatures
from MLVcode.computeJunctions import _assign_junctions
from MLVcode.computeLength import _assign_lengths, _contours
from MLVcode.computeOrientation import _orientations


_PROPERTIES = ("orientation", "length", "curvature", "junctions")


def computeContourProperties(vecLD, whichProps=_PROPERTIES):
    """
    Computes contour properties for the vectorized line drawing.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        whichProps (str or list, optional): String or list of strings defining which properties to compute.
            Options are: 'orientation', 'length', 'curvature', 'junctions'.
            Default is ['orientation', 'length', 'curvature', 'junctions'].

    Returns:
        LineDrawingStructure: A vector LD of structs with the requested contour properties added.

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
    if isinstance(whichProps, str):
        whichProps = [whichProps]
    requested = {name.lower() for name in whichProps}
    unknown = requested.difference(_PROPERTIES)
    if unknown:
        raise ValueError("Unknown property: " + ", ".join(sorted(unknown)))

    # Compute shared dependencies once from the current segments. A drawing
    # loaded from a MAT file may contain measurements from an older version.
    contours = _contours(vecLD)
    if requested & {"curvature", "junctions"}:
        requested.update(("orientation", "length"))
    if "orientation" in requested:
        vecLD["orientations"] = _orientations(contours)
    if "length" in requested:
        _assign_lengths(vecLD, contours)
    if "curvature" in requested:
        _assign_curvatures(vecLD, contours)
    if "junctions" in requested:
        _assign_junctions(vecLD, contours)
    return vecLD
