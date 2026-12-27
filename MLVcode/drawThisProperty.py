from MLVcode.drawLinedrawing import drawLinedrawing
from MLVcode.drawLinedrawingProperty import drawLinedrawingProperty
from MLVcode.drawMATproperty import drawMATproperty


def drawThisProperty(vecLD, property, *, ax=None):
    """
    Draws specific properties of a vectorized line drawing based on the specified property.

    This function allows for the visualization of various properties of a line drawing. 
    It supports basic drawing of the original line drawing as well as specific properties 
    like length, orientation, curvature, junctions, parallelism, separation, and mirror symmetry.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.
        property (str): The specific property to visualize. Supported properties include 
        'original', 'length', 'orientation', 'curvature', 'junctions', 'parallelism', 
        'separation', and 'mirror'. The function is case-insensitive.

        ax (optional): Existing Matplotlib axes.

    Returns:
        The axes containing the drawing.

    Raises:
        ValueError: If the property is unknown.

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
    if name == "original":
        return drawLinedrawing(vecLD, ax=ax)
    if name in ("length", "orientation", "curvature", "junctions"):
        return drawLinedrawingProperty(vecLD, name, ax=ax)
    if name in ("parallelism", "separation", "mirror", "taper"):
        return drawMATproperty(vecLD, name, ax=ax)
    raise ValueError(f"Unknown property: {property}")
