"""Shared binning and length normalization for the public get*Stats functions."""

import numpy as np

from MLVcode.computeLength import computeLength


def bin_count(value):
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, np.integer)) or value < 1):
        raise ValueError("Number of bins must be a positive integer")
    return int(value)


def log_bins(bounds, count):
    limits = np.asarray(bounds, dtype=float).reshape(-1)
    if (limits.size != 2 or not np.all(np.isfinite(limits))
            or not 0 <= limits[0] <= limits[1]):
        raise ValueError("Expected two finite, nondecreasing, nonnegative bounds")
    edges = np.linspace(*np.log10(limits + 1), count + 1)
    if edges[0] == edges[-1]:
        centers = np.full(count, limits[0])
    else:
        centers = 10 ** ((edges[:-1] + edges[1:]) / 2) - 1
    return edges, centers


def contour_lengths(vecLD, need_segments=False):
    if "contourLengths" not in vecLD or (need_segments and "lengths" not in vecLD):
        computeLength(vecLD)
    lengths = np.asarray(vecLD["contourLengths"], dtype=float).reshape(-1)
    if lengths.size != np.asarray(vecLD["numContours"]).item():
        raise ValueError("Expected one total length per contour")
    return lengths


def vectors(values, count):
    """One 1-D vector per contour from Python lists or scipy.io.loadmat cells."""
    if isinstance(values, np.ndarray) and values.dtype == object and values.size == count:
        values = values.reshape(-1)
    if count == 1:
        while isinstance(values, (list, tuple, np.ndarray)) and np.size(values) == 1:
            values = np.asarray(values).item()
        values = [values]
    elif len(values) == 1:
        values = values[0]
    if len(values) != count:
        raise ValueError("Expected one property vector per contour")
    return [np.asarray(v, dtype=float).reshape(-1) for v in values]


def weighted_rows(vecLD, values, edges):
    """Use the higher bin at a boundary, and include both tails in the end bins."""
    count = len(values)
    weights = vectors(vecLD["lengths"], count)
    hist = np.zeros((count, len(edges) - 1))
    for c, (samples, lengths) in enumerate(zip(values, weights)):
        indices = np.searchsorted(edges[1:-1], samples, side="right")
        hist[c] = np.bincount(indices, weights=lengths, minlength=hist.shape[1])
    return hist


def center_counts(samples, edges):
    """Match MATLAB hist(samples, centers), including ties in the lower bin."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    indices = np.searchsorted(edges[1:-1], samples[np.isfinite(samples)], side="left")
    return np.bincount(indices, minlength=len(edges) - 1)


def normalize(hist, lengths):
    """Counts per 10,000 pixels, with zeros for zero-length contours."""
    return np.divide(hist, lengths, out=np.zeros_like(hist, dtype=float),
                     where=lengths > 0) * 10000


def store_rows(vecLD, name, rows, bins, lengths):
    title = name.capitalize()
    vecLD[name + "Bins"] = bins
    vecLD[name + "Histograms"] = rows
    vecLD["norm" + title + "Histograms"] = normalize(rows, lengths[:, None])
    total = rows.sum(axis=0)
    vecLD["sum" + title + "Histogram"] = total
    vecLD["normSum" + title + "Histogram"] = normalize(total, lengths.sum())
    return total
