import math

import matplotlib.pyplot as plt

from MLVcode.drawThisProperty import drawThisProperty


def drawAllProperties(vecLD, mode="subplot",
                      properties=("Original", "Length", "Orientation", "Curvature",
                                  "Junctions", "Mirror", "Parallelism", "Separation")):
    """
    Draws the original line drawing and all of its properties.

    Input:
        vecLD - the vectorized line drawing to be drawn
        mode - one of: 'subplot' - draw properties into one figure using subplot (default)
                       'separate' - draw properties into separate figures
        properties - a cell array of text labels of the properties to be drawn
                     default: ['Original', 'Length', 'Orientation', 'Curvature', 'Junctions', 'mirror', 'parallelism', 'separation']

    Return:
        A single Matplotlib figure in subplot mode or a list of figures
        in separate mode. Call plt.show() when ready to display them.

    See also drawLinedrawing, drawLinedrawingProperty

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
    names = [properties] if isinstance(properties, str) else list(properties)
    if mode == "separate":
        return [drawThisProperty(vecLD, name).figure for name in names]
    if mode != "subplot":
        raise ValueError(f"Unknown mode: {mode}")
    if not names:
        return plt.figure()

    rows = math.ceil(math.sqrt(len(names)))
    cols = math.ceil(len(names) / rows)
    fig = plt.figure(figsize=(5 * cols, 4 * rows), layout="constrained")
    for i, name in enumerate(names, 1):
        ax = fig.add_subplot(rows, cols, i)
        drawThisProperty(vecLD, name, ax=ax)
    return fig
