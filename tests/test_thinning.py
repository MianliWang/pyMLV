"""Checks for the opt-in, zero-padded thinning operator."""

import numpy as np
import pytest
from scipy import ndimage

from MLVcode._thinning import thin


@pytest.mark.parametrize("mask", [
    np.zeros((7, 15)), np.ones((1, 17)), np.ones((23, 1)), np.eye(13),
    np.fliplr(np.eye(17)), np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]]),
])
def test_preserve_empty_masks_single_pixel_strokes_and_endpoints(mask):
    result = thin(mask)
    np.testing.assert_array_equal(result, mask)
    assert result.dtype == np.bool_
    assert not np.shares_memory(result, mask)


@pytest.mark.parametrize("density", [0.1, 0.5, 0.9, 1.0])
def test_thinning_is_a_fixed_point_and_keeps_input(density):
    mask = np.random.default_rng(728).random((37, 52)) < density
    saved = mask.copy()
    result = thin(mask)
    np.testing.assert_array_equal(mask, saved)
    assert not np.any(result & ~mask)
    np.testing.assert_array_equal(thin(result), result)
    # An 8-connected foreground pairs with a 4-connected background.
    def topology(image):
        _, components = ndimage.label(image, np.ones((3, 3)))
        _, background = ndimage.label(~np.pad(image, 1))
        return components, background - 1

    assert topology(mask) == topology(result)


def test_directional_ties_at_the_frame():
    # In particular a two-pixel-wide island must not disappear.
    np.testing.assert_array_equal(thin(np.ones((2, 2))), np.eye(2))
    np.testing.assert_array_equal(thin(np.ones((3, 3))),
                                  [[1, 0, 0], [1, 1, 0], [1, 0, 1]])


def test_native_rectangle_skeleton():
    expected = np.zeros((7, 11), dtype=bool)
    for i in range(3):
        expected[[i, i, -1-i, -1-i], [i, -1-i, i, -1-i]] = True
    expected[3, 2:9] = True
    np.testing.assert_array_equal(thin(np.ones_like(expected)), expected)


def test_invalid_mask_or_method():
    for mask in ([], np.ones((0, 4)), np.ones((3, 4, 3))):
        with pytest.raises(ValueError):
            thin(mask)
    with pytest.raises(ValueError):
        thin(np.eye(4), "unknown")
