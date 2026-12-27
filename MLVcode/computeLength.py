import numpy as np


def _contours(vecLD):
    """Get float N-by-4 segments from MATLAB cells or a flat Python list.

    scipy.io.loadmat(..., simplify_cells=True) squeezes both single-contour
    drawings and single-segment contours. Keep the input representation
    untouched and restore those axes locally.
    """
    count = np.asarray(vecLD["numContours"]).item()
    if not np.isfinite(count) or count < 0 or int(count) != count:
        raise ValueError("numContours must be a nonnegative integer")
    raw = vecLD["contours"]
    if isinstance(raw, np.ndarray) and raw.dtype == object and raw.size == count:
        raw = raw.reshape(-1)
    if count == 1:
        # One contour can be wrapped in a cell, a list, both, or neither.
        raw = [raw]
    elif len(raw) == 1:
        raw = raw[0]
    if len(raw) != count:
        raise ValueError("numContours does not match the number of contours")

    contours = []
    for c, lines in enumerate(raw):
        while isinstance(lines, (list, tuple, np.ndarray)):
            if isinstance(lines, np.ndarray) and lines.ndim == 0:
                lines = lines.item()
            elif len(lines) == 1:
                lines = lines[0]
            else:
                break
        segments = np.asarray(lines, dtype=float)
        if segments.size == 0:
            segments = segments.reshape(0, 4)
        elif segments.shape == (4,):
            segments = segments[None, :]
        if segments.ndim != 2 or segments.shape[1] != 4:
            raise ValueError(f"Contour {c} must have four coordinates per segment")
        if not np.all(np.isfinite(segments)):
            raise ValueError(f"Contour {c} coordinates must be finite")
        contours.append(segments)
    return contours


def _image_size(vecLD):
    """Return width and height for geometry operations in image coordinates."""
    size = np.asarray(vecLD["imsize"], dtype=float).ravel()
    if size.size != 2 or not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError("imsize must contain a positive width and height")
    return size


def _new_drawing(vecLD, contours):
    """Copy drawing metadata and discard measurements of the old segments."""
    fields = vecLD.dtype.names if isinstance(vecLD, np.void) else vecLD
    result = {key: vecLD[key] for key in ("originalImage", "imsize", "lineMethod")
              if key in fields}
    lines = [np.array(c, dtype=float, copy=True) for c in contours]
    if np.ndim(vecLD["numContours"]) == 2:
        # Keep the original MATLAB-style row-cell layout for notebook users.
        cells = np.empty((1, len(lines)), dtype=object)
        cells[0, :] = lines
        result.update(numContours=np.array([[len(lines)]]), contours=cells)
    else:
        result.update(numContours=len(lines), contours=lines)
    return result


def _lengths(contours):
    lengths = []
    for lines in contours:
        dx = lines[:, 2] - lines[:, 0]
        dy = lines[:, 3] - lines[:, 1]
        lengths.append(np.sqrt(dx * dx + dy * dy))
    return lengths


def _assign_lengths(vecLD, contours):
    lengths = _lengths(contours)
    # Preserve the nested output used by the original Python notebook.
    vecLD["lengths"] = [lengths]
    vecLD["contourLengths"] = np.array([x.sum() for x in lengths]).reshape(-1, 1)


def computeLength(vecLD):
    """
    Computes the length for the contours in the vectorized line drawing vecLD.

    Args:
        vecLD (LineDrawingStructure): The vectorized line drawing data structure.

    Returns:
        LineDrawingStructure: A vector LD of structs with length information added.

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
    _assign_lengths(vecLD, _contours(vecLD))
    return vecLD
