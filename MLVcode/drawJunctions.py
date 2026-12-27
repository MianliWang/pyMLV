import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
import numpy as np

from MLVcode.drawLinedrawing import drawLinedrawing
from MLVcode.generateFeatureDensityMap import _junction_points


def drawJunctions(Junctions, types=("T", "Y", "X", "Arrow", "Star"),
                  MarkerSize=10, colors=None, *, ax=None):
    """
    Draws the junctions into the current figure.

    Args:
        Junctions (array or LineDrawingStructure): The junctions to be drawn. E.g., from vecLD.junctions.
            Alternatively, you can provide the entire vectorized line drawing with the junctions included (LineDrawingStructure).

        types (list of str, optional): A list of junction types to be drawn in order. You can use any combination of 'T', 'Y', 'X', 'Arrow', 'Star'.
            Pass an empty list to include all junctions.

        MarkerSize (int, optional): The size of the marker for the junctions. Default is 10.

        colors (array-like, optional): An Nx3 array of RGB values to be used as colors for the markers.
            Default is to use the default color map specified by Matplotlib for line plots.

        ax (optional): Existing Matplotlib axes.

    Returns:
        The axes containing the drawing.

    See also:
        drawLinedrawing
        drawLinedrawingProperty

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
    if isinstance(Junctions, dict) and "contours" in Junctions:
        ax = drawLinedrawing(Junctions, ax=ax)
        Junctions = Junctions.get("junctions", [])
    if ax is None:
        ax = plt.gca()
    kinds, points = _junction_points(Junctions)
    if types is None or not np.size(types):
        types = list(dict.fromkeys(kinds))
    requested = np.asarray(types).ravel().tolist()
    present = [kind for kind in requested if kind in kinds]
    if colors is None or not np.size(colors):
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    elif is_color_like(colors):
        colors = [colors]
    for t, kind in enumerate(present):
        x, y = points[kinds == kind].T
        ax.scatter(x, y, color=colors[t % len(colors)], s=MarkerSize ** 2,
                   marker="o", label=kind, zorder=3)
    if present:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.set_aspect("equal")
    ax.yaxis.set_inverted(True)
    ax.set_title("Junctions")
    return ax
