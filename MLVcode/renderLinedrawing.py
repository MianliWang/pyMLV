"""Rasterization shared by the forward and inverse medial-axis mappings."""

import numpy as np
from PIL import Image, ImageDraw

from MLVcode.computeLength import _contours


def _size(imsize):
    size = np.asarray(imsize, dtype=float).ravel()
    if size.size != 2 or not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError("imsize must contain positive, finite width and height")
    return size


def _rasterize(contours, source_size, target_size):
    """Draw independent segments without connecting gaps between endpoints."""
    image = Image.new("1", tuple(target_size), color=1)
    draw = ImageDraw.Draw(image)
    scale = np.tile(target_size / source_size, 2)
    for segments in contours:
        for line in np.rint(segments * scale).astype(int):
            draw.line(line.tolist(), fill=0)
    return np.asarray(image, dtype=bool)


def renderLinedrawing(vecLD, imsize=None):
    """Render zero-based x/y segments as black (False) lines on white (True).

    Both source and target imsize are [width, height]. Pixel coordinates
    are rounded to the nearest integer. Pillow's line rasterization can
    differ from MATLAB insertShape, especially for diagonal segments.
    """
    source = _size(vecLD["imsize"])
    target = source if imsize is None else _size(imsize)
    target = np.rint(target).astype(int)
    if np.any(target < 1):
        raise ValueError("Rendered image must have at least one pixel per dimension")
    return _rasterize(_contours(vecLD), source, target)
