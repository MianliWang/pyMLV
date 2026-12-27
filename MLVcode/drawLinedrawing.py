import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from MLVcode.computeLength import _contours
from MLVcode.renderLinedrawing import _size


def _draw_segments(vecLD, colors, line_width, ax):
    """Draw independent x1,y1,x2,y2 segments in image coordinates."""
    contours = _contours(vecLD)
    width, height = _size(vecLD["imsize"])
    if ax is None:
        _, ax = plt.subplots()
    if any(len(lines) for lines in contours):
        segments = np.concatenate(contours).reshape(-1, 2, 2)
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=line_width))
    ax.set_aspect("equal")
    ax.set(xlim=(0, width), ylim=(height, 0), xticks=[], yticks=[])
    ax.set_axis_off()
    return ax


def drawLinedrawing(vecLD, lineWidth=1, color=(0, 0, 0), *, ax=None):
    """
    Draws a line drawing from a data structure into a figure.

    Args:
        vecLD (LineDrawingStructure): A line drawing structure.
        linewidth (int, optional): The width of the contour lines in pixels. Default is 1.
        color (list of int, optional): The RGB color for drawing the contours. Default is [0, 0, 0] (black).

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
    ax = _draw_segments(vecLD, color, lineWidth, ax)
    names = np.asarray(vecLD.get("originalImage", "")).ravel()
    title = f"Original - {names[0]}" if names.size and names[0] else "Original"
    ax.set_title(title)
    return ax
