from MLVcode.drawLinedrawing import drawLinedrawing
from MLVcode.generateFeatureDensityMap import _mat_samples


def drawMATproperty(vecLD, property, markerSize=1, *, ax=None):
    """
    Draws a colored line drawing with line color determined by the MAT property
    indicated by 'property'.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing.
        property (str): A string indicating the MAT property, which can be one of: 'mirror', 'parallelism', 'separation'.
        markerSize (int, optional): The size of the '.' marker used for drawing the property onto the contours. Default is 1.
        Missing properties are marked as uncomputed in the title.

        ax (optional): Existing Matplotlib axes.

    Returns:
        The axes containing the drawing.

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
    ax = drawLinedrawing(vecLD, ax=ax)
    if name + "_allX" not in vecLD:
        ax.set_title(f"{name.capitalize()} (not computed)")
        return ax
    x, y, scores = _mat_samples(vecLD, name)
    points = ax.scatter(x, y, s=markerSize, c=scores, cmap="jet",
                        vmin=0, vmax=1, zorder=3)
    bar = ax.figure.colorbar(points, ax=ax)
    bar.set_ticks([0, 0.5, 1], labels=["lowest", "intermediate", "highest"])
    ax.set_title(name.capitalize())
    return ax
