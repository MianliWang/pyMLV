import numpy as np


def unique3D(data):
    """
    Finds the number of distinct values in a 3D array and their counts.

    This function flattens a 3D array into a 1D array and then finds the unique values 
    in this array along with their counts.

    Args:
        data (numpy.ndarray): A 3D numpy array.

    Returns:
        tuple: A tuple (unique, counts) where:
            unique (numpy.ndarray): A 1D array of unique values found in the input data.
            counts (numpy.ndarray): The corresponding counts of each unique value.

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
    return np.unique(data, return_counts=True)

def unique2D(data):
    """
    Count distinct rows in a matrix. Use unique1D to count scalar values.

    Args:
        data (numpy.ndarray): A 2D numpy array.

    Returns:
        tuple: A tuple (unique, counts) where:
            unique (numpy.ndarray): A matrix with one row per distinct input row.
            counts (numpy.ndarray): The corresponding counts of each row.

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
    data = np.asarray(data)
    if data.ndim > 2:
        data = data.reshape(-1, data.shape[-1])
    return np.unique(data, axis=0, return_counts=True)

def unique1D(data):
    """
    Finds the number of distinct values in a 1D array and their counts.

    This function finds the unique values in a 1D array and their corresponding counts.

    Args:
        data (numpy.ndarray): A 1D numpy array.

    Returns:
        tuple: A tuple (unique, counts) where:
            unique (numpy.ndarray): A 1D array of unique values found in the input data.
            counts (numpy.ndarray): The corresponding counts of each unique value.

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
    unique, counts = np.unique(data, return_counts=True)
    return unique, counts
