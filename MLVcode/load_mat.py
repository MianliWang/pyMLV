import numpy as np
import scipy.io as sio

from MLVcode.computeLength import _contours, _new_drawing

def load_mat(filename):
    """
    Loads a MATLAB file (.mat) and returns its contents.

    This function reads a specified .mat file and returns its contents as a dictionary. 
    The keys in the dictionary correspond to variable names stored in the .mat file.

    Args:
        filename (str): The path and name of the .mat file to be loaded.

    Returns:
        dict: A dictionary containing variables loaded from the .mat file.

    Notes:
    - This function uses SciPy's `loadmat` method from the `io` module.
    - The .mat file should be in MATLAB format (version 5 and above).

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
    mat = sio.loadmat(filename)
    return mat


def load_drawings(filename):
    """Load vecLD structs from a SciPy-readable MAT file as fresh drawings.

    Preserve [width, height] and the file's original coordinates. Discard
    cached MATLAB measurements, whose junction IDs use one-based indexing.
    Use load_mat instead if you explicitly need the original fields.
    """
    data = sio.loadmat(filename, variable_names=["vecLD"], simplify_cells=True)
    if "vecLD" not in data:
        raise ValueError("Expected a vecLD variable in the MAT file")
    drawings = []
    for item in np.asarray(data["vecLD"], dtype=object).reshape(-1, order="F"):
        if not isinstance(item, dict) or not {"contours", "numContours"} <= item.keys():
            raise ValueError("Expected a vecLD structure with contours and numContours")
        drawings.append(_new_drawing(item, _contours(item)))
    return drawings
