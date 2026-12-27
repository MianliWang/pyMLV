from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from MLVcode.computeLength import _contours
from MLVcode.drawLinedrawing import _draw_segments
from MLVcode.predictContoursByStatsModel import predictContoursByStatsModel


def drawContoursByStatsModel(vecLD, Mdl, lineWidth=1, includeColorbar=True, *, ax=None):
    """
    Draws a colored line drawing with line color determined by the predictions of Mdl for each contour.

    Args:
        vecLD (dict): A line drawing structure.
        Mdl (model): The pre-trained regression model to be applied to contour features.
        lineWidth (int, optional): The width of the contour lines in pixels. Defaults to 1.
        includeColorbar (bool, optional): Whether to include a colorbar. Defaults to True.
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
    scores = np.asarray(predictContoursByStatsModel(vecLD, Mdl), dtype=float).ravel()
    contours = _contours(vecLD)
    if len(scores) != len(contours) or not np.all(np.isfinite(scores)):
        raise ValueError("Expected one finite model score per contour")
    if not len(scores):
        return _draw_segments(vecLD, [], lineWidth, ax)

    low, high = scores.min(), scores.max()
    # A constant prediction maps to one color and one tick, with an explicit
    # nonzero range to keep the colorbar and line colors synchronized.
    norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
    scale = ScalarMappable(norm=norm, cmap="jet")
    colors = np.repeat(scale.to_rgba(scores), [len(lines) for lines in contours], axis=0)
    ax = _draw_segments(vecLD, colors, lineWidth, ax)
    if includeColorbar:
        ticks = np.linspace(low, high, 3) if high > low else [low]
        ax.figure.colorbar(scale, ax=ax, ticks=ticks)
    return ax
