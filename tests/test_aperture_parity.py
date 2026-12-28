"""Boundary cases shared with the MATLAB aperture tests."""

import numpy as np

from MLVcode.applyCircularAperture import applyCircularAperture


def clip(lines, radius=5):
    drawing = dict(imsize=[20, 20], contours=[lines], numContours=1)
    return applyCircularAperture(drawing, radius)["contours"]


def test_tangent_and_outward_contacts_are_not_segments():
    # The tangent at (13, 14) has direction (4, -3).
    for line in ([9, 17, 17, 11], [13, 14, 16, 18], [13, 14, 17, 11]):
        assert clip([line]) == []
        assert clip([line[2:] + line[:2]]) == []


def test_boundary_join_and_inward_chord():
    lines = [[10, 10, 13, 14], [13, 14, 10, 11]]
    [joined] = clip(lines)
    np.testing.assert_array_equal(joined, lines)
    [chord] = clip([[13, 14, 4, 2]])
    np.testing.assert_array_equal(chord, [[13, 14, 7, 6]])


def test_excursion_splits_even_when_it_retraces():
    a, b = clip([[10, 10, 16, 18], [16, 18, 10, 10]])
    np.testing.assert_array_equal(a, [[10, 10, 13, 14]])
    np.testing.assert_array_equal(b, [[13, 14, 10, 10]])
    result = clip([[10, 10, 13, 14], [13, 14, 16, 18], [16, 18, 13, 14], [13, 14, 10, 10]])
    np.testing.assert_array_equal(result, [a, b])


def test_short_positive_segments_and_near_tangency():
    y = 15 - 1e-8
    [chord] = clip([[0, y, 20, y]])
    half = np.sqrt((15 - y) * (y - 5))
    np.testing.assert_allclose(chord, [[10 - half, y, 10 + half, y]], atol=1e-10, rtol=0)
    assert clip([[0, 15 + 1e-8, 20, 15 + 1e-8]]) == []
    lines = [[10, 10, np.nextafter(10.0, 11.0), 10]]
    [short] = clip(lines)
    np.testing.assert_array_equal(short, lines)


def test_odd_unsigned_image_dimensions():
    drawing = dict(imsize=np.array([21, 11], dtype=np.uint16),
                   contours=[[[1, 5.5, 20, 5.5]]], numContours=1)
    [actual] = applyCircularAperture(drawing)["contours"]
    np.testing.assert_array_equal(actual, [[5, 5.5, 16, 5.5]])
