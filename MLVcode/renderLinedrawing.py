"""Rasterization shared by the forward and inverse medial-axis mappings."""

import numpy as np
from PIL import Image, ImageDraw

from MLVcode.computeLength import _contours


def _size(imsize):
    size = np.asarray(imsize, dtype=float).ravel()
    if size.size != 2 or not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError("imsize must contain positive, finite width and height")
    return size


def _round_pixels(values):
    """Round half away from zero, including after image rescaling."""
    magnitude = np.abs(values)
    integer = np.floor(magnitude)
    return np.copysign(integer + (magnitude - integer >= 0.5), values)


def _clip_endpoint(a, b, other_a, other_b, bound):
    """Intersect with a=bound and round the displacement from b."""
    numerator = (bound - a) * (other_b - b)
    delta = other_a - a
    offset = (abs(numerator) + abs(delta) // 2) // abs(delta)
    return b - offset if numerator * delta < 0 else b + offset


def _segment_indices(line, width, height):
    """Yield zero-based column-major offsets for one segment."""
    x, y, end_x, end_y = line
    if x == end_x and y == end_y:
        return
    # Clip each endpoint in turn, accounting for rounding of the other.
    for _ in range(2):
        if (max(x, end_x) < 1 or min(x, end_x) > width
                or max(y, end_y) < 1 or min(y, end_y) > height):
            return
        original_x, original_y = x, y
        if not 1 <= y <= height:
            edge = 1 if y < 1 else height
            x = _clip_endpoint(y, x, end_y, end_x, edge)
            y = edge
        if not 1 <= x <= width:
            if max(x, end_x) < 1 or min(x, end_x) > width:
                return
            edge = 1 if x < 1 else width
            # If the first intersection missed the image, intersect the
            # original line again. Reusing a rounded point bends the line.
            y = _clip_endpoint(original_x, original_y, end_x, end_y, edge)
            x = edge
        x, y, end_x, end_y = end_x, end_y, x, y
    steep = abs(end_y - y) > abs(end_x - x)
    if steep:
        x, y, end_x, end_y = y, x, end_y, end_x
    major, minor = (height, width) if steep else (width, height)
    if x > end_x:
        x, y, end_x, end_y = end_x, end_y, x, y
    dx = end_x - x
    dy = abs(end_y - y)
    direction = 1 if end_y >= y else -1
    # Step only along the visible part of the major axis. The numerator
    # keeps exact half-pixel decisions independent of floating point.
    for a in range(max(x, 1), min(end_x, major) + 1):
        b = y + direction * (((a - x) * dy + dx // 2) // dx) if dx else y
        if 1 <= b <= minor:
            col, row = (b, a) if steep else (a, b)
            yield (col - 1) * height + (row - 1)


def _portable_indices(segments, source_size, target_size):
    width, height = map(int, target_size)
    scaled = _round_pixels(segments * np.tile(target_size / source_size, 2))
    lines = scaled.astype(np.int64).tolist()
    return np.fromiter((i for line in lines for i in _segment_indices(line, width, height)),
                       dtype=np.intp)


def _rasterize(contours, source_size, target_size, *, mode="python"):
    """Draw independent segments without connecting gaps between endpoints."""
    if mode == "portable":
        width, height = target_size
        image = np.ones((width, height), dtype=bool)
        for segments in contours:
            image.flat[_portable_indices(segments, source_size, target_size)] = False
        return image.T
    if mode != "python":
        raise ValueError("mode must be 'python' or 'portable'")
    image = Image.new("1", tuple(target_size), color=1)
    draw = ImageDraw.Draw(image)
    scale = np.tile(target_size / source_size, 2)
    for segments in contours:
        for line in np.rint(segments * scale).astype(int):
            draw.line(line.tolist(), fill=0)
    return np.asarray(image, dtype=bool)


def renderLinedrawing(vecLD, imsize=None, *, mode="python"):
    """Render x/y segments as black (False) lines on white (True).

    Both source and target imsize are [width, height]. The default keeps
    zero-based Pillow coordinates. For drawings with MATLAB's one-based
    coordinates, choose mode="portable" here and in MATpropertiesToContours.
    It uses the same one-pixel line rule as MATLAB's portable renderer.
    """
    source = _size(vecLD["imsize"])
    target = source if imsize is None else _size(imsize)
    target = (_round_pixels(target) if mode == "portable" else np.rint(target)).astype(int)
    if np.any(target < 1):
        raise ValueError("Rendered image must have at least one pixel per dimension")
    return _rasterize(_contours(vecLD), source, target, mode=mode)
