import numpy as np


def _difference(values):
    """Forward difference with the final difference repeated at the endpoint."""
    if len(values) < 2:
        return np.zeros_like(values)
    delta = np.diff(values)
    return np.append(delta, delta[-1])


def getBranchDerivative(branch):
    """
    Calculates the smoothed radius and its derivatives along with the derivatives 
    of the x and y coordinates for a given branch structure.

    This function takes in a branch structure containing radius and coordinate information 
    and computes the derivatives of these quantities. The radius is first smoothed using 
    a moving mean filter before computing the derivatives.

    Args:
        branch (dict): A dictionary containing the following keys:
            - 'Radius' (list or ndarray): The radius values along the branch.
            - 'X' (list or ndarray): The x-coordinates of points along the branch.
            - 'Y' (list or ndarray): The y-coordinates of points along the branch.

    Returns:
        tuple:
            - R (ndarray): The smoothed radius values along the branch.
            - dR (ndarray): The derivative of the radius values.
            - dX (ndarray): The derivative of the x-coordinates.
            - dY (ndarray): The derivative of the y-coordinates.

    Notes:
    - Radius uses the mean of the previous and current sample (window size 2).
    - All three derivatives repeat the last forward difference at the endpoint.
    - If the radius array contains only a single value, the derivatives are set to zero.

    Raises:
        KeyError: If a required field is missing. 'R' is accepted for 'Radius'.
        ValueError: If coordinates and radii have different lengths.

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
    radius = np.asarray(branch["Radius"] if "Radius" in branch else branch["R"],
                        dtype=float).ravel().copy()
    x = np.asarray(branch["X"], dtype=float).ravel()
    y = np.asarray(branch["Y"], dtype=float).ravel()
    if not len(radius) == len(x) == len(y):
        raise ValueError("X, Y and Radius must have equal lengths")
    # MATLAB movmean(radius, 2) uses the previous and current samples.
    radius[1:] = (radius[:-1] + radius[1:]) / 2
    return radius, _difference(radius), _difference(x), _difference(y)
