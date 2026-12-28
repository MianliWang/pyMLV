"""Portable one-pixel strokes on MATLAB-coordinate drawings."""

import numpy as np
import pytest

from MLVcode.MATpropertiesToContours import MATpropertiesToContours
from MLVcode.renderLinedrawing import renderLinedrawing


def drawing(*lines):
    return dict(imsize=[10, 9], numContours=len(lines), contours=list(lines))


def test_one_based_frame_and_no_artificial_connector():
    d = drawing(np.array([[1, 1, 4, 1], [7, 9, 10, 9]], dtype=np.uint16))
    expected = np.ones((9, 10), dtype=bool)
    expected[0, :4] = expected[8, 6:] = False
    np.testing.assert_array_equal(renderLinedrawing(d, mode="portable"), expected)
    # Existing callers still use the zero-based Pillow rendering.
    assert not renderLinedrawing(d)[1, 1:5].any()
    assert renderLinedrawing(d)[0, :4].all()


def test_rescale_then_round_half_away_from_zero():
    d = drawing([1, 1, 9, 1])
    image = renderLinedrawing(d, [4.5, 4.5], mode="portable")
    assert image.shape == (5, 5)
    assert not image[0].any() and image[1:].all()


def test_clipped_strokes_and_empty_drawings():
    d = drawing([-20, 9, 20, 9], [11, 1, 11, 9], [1, 0, 1, 10])
    image = renderLinedrawing(d, mode="portable")
    assert not image[8].any() and not image[:, 0].any()
    assert image[:8, 1:].all()
    assert renderLinedrawing(drawing(), mode="portable").all()
    with pytest.raises(ValueError, match="mode"):
        renderLinedrawing(drawing(), mode="unexpected")


@pytest.mark.parametrize("line, pixels", [
    ([1, 1, 9, 5], [1, 11, 20, 30, 39, 49, 58, 68, 77]),
    ([9, 1, 5, 9], [44, 45, 51, 52, 58, 59, 65, 66, 73]),
    ([2.5, 2.5, 6.5, 4.5], [21, 31, 40, 50, 59]),
    ([2, 2, 2, 2], []),
    ([0, 2, 1, 3], [3]),
    ([-14, -7, 11, 5], [19, 28, 38, 47, 57, 66, 76, 85]),
    ([11, 5, -14, -7], [10, 20, 29, 39, 48, 58, 67, 77, 86]),
    ([7, 3, -2, 10], [8, 16, 24, 32, 41, 49, 57]),
    ([-21, 10, 21, -8], [1]),
    ([12, 12, 8.5, -2.5], [82, 83]),
])
def test_insertshape_one_based_pixel_indices(line, pixels):
    # R2025b insertShape, 'SmoothEdges', false, width 1. Reversing a
    # doubly clipped stroke can change the rounded intersection.
    image = renderLinedrawing(drawing(line), mode="portable")
    np.testing.assert_array_equal(np.flatnonzero(~image.T) + 1, pixels)


def test_inverse_uses_same_pixels_once_in_column_major_order():
    d = drawing([[1, 1, 8, 6], [8, 6, 8, 1], [1, 1, 8, 6]])
    mask = renderLinedrawing(d, mode="portable")
    values = np.arange(1, mask.size + 1).reshape(mask.shape).astype(float)
    values[0, 0] = 0
    values[0, 7] = np.nan
    x, y = np.nonzero(~mask.T)
    valid = np.isfinite(values[y, x]) & (values[y, x] != 0)
    result = MATpropertiesToContours(d, values, "mirror", mode="portable")
    np.testing.assert_array_equal(result["mirror_allX"], x[valid])
    np.testing.assert_array_equal(result["mirror_allY"], y[valid])
    np.testing.assert_array_equal(result["mirror_allScores"], values[y[valid], x[valid]])
    assert len(result["mirror"][0]) == np.sum(~mask)
    assert np.isnan(result["mirror"][0]).sum() == 2
