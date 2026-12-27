from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from MLVcode.drawLinedrawing import drawLinedrawing, _draw_segments
from MLVcode.drawJunctions import drawJunctions
from MLVcode.computeColorIndex import computeColorIndex


def drawLinedrawingProperty(vecLD, property, lineWidth=1, *, ax=None):
    """
    Draws a colored line drawing with line color determined by a specified property
    from a data structure into a figure.

    Args:
        vecLD (LineDrawingStructure): A line drawing structure.
        property (str): The property to determine line color, which can be one of 'orientation', 'length', 'curvature', 'junctions'.
        lineWidth (int, optional): The width of the contour lines in pixels. Default is 1.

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
    if name == "junctions":
        ax = drawLinedrawing(vecLD, lineWidth, ax=ax)
        return drawJunctions(vecLD.get("junctions", []), ax=ax)

    indices, cmap = computeColorIndex(vecLD, name)
    colors = cmap(np.concatenate(indices) - 1) if indices else []
    ax = _draw_segments(vecLD, colors, lineWidth, ax)
    labels = {
        "length": ["short", "long"],
        "curvature": ["straight", "angular"],
        "orientation": ["horizontal", "vertical", "horizontal"],
    }[name]
    scale = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    bar = ax.figure.colorbar(scale, ax=ax)
    bar.set_ticks(np.linspace(0, 1, len(labels)), labels=labels)
    ax.set_title(name.capitalize())
    return ax
