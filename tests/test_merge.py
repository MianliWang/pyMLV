"""Regression cases for line fitting and duplicate contour removal."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from MLVcode.getDistanceFromLineSegment import getDistanceFromLineSegment
from MLVcode.mergeLineSegments import mergeLineSegments, removeDuplicatedContours


def drawing(*contours):
    return {"numContours": len(contours), "contours": list(contours)}


def lines(points):
    xy = np.asarray(points)
    return np.column_stack((xy[:-1], xy[1:]))


@pytest.mark.parametrize("points,expected", [
    ([], 0),
    ([[1, 1]], 0),
    ([[1, 1], [3, 2]], 0),
    ([[1, 5], [3, 2], [4, 6], [7, 5]], 2),
    ([[5, 1], [4, 3], [8, 4], [5, 7]], 2),
    ([[1, 1], [1, 3], [4, 4]], np.sqrt(2)),
    ([[4, 2], [7, 5], [4, 2]], 3),
    ([[1, 1], [9, 1], [4, 1]], 0),
])
def test_mean_perpendicular_distance(points, expected):
    assert_allclose(getDistanceFromLineSegment(points), expected)


def test_distance_is_safe_on_decreasing_unsigned_coordinates():
    xy = np.array([[600, 400], [600, 100], [200, 100]], dtype=np.uint16)
    with np.errstate(all="raise"):
        for points in (xy, xy[::-1]):
            assert_allclose(getDistanceFromLineSegment(points), 240)


def test_fit_keeps_shared_vertex_and_preserves_input():
    xy = [[0, 0], [0, 10], [0, 20], [10, 20], [20, 20], [30, 20]]
    d = drawing(lines(xy))
    d.update(imsize=[30, 20], lengths="stale", junctions="stale")
    result = mergeLineSegments(d, 1)
    assert_array_equal(result["contours"][0], [[0, 0, 0, 20], [0, 20, 30, 20]])
    assert result["imsize"] == [30, 20]
    assert "lengths" not in result and "junctions" not in result
    assert_array_equal(d["contours"][0], lines(xy))
    assert_array_equal(mergeLineSegments(d, 10)["contours"][0], [[0, 0, 30, 20]])


def test_threshold_is_inclusive_and_last_two_points_follow_matlab():
    xy = [[0, 0], [1, 1], [2, 0], [3, 0], [3, 9]]
    d = drawing(lines(xy))
    assert_array_equal(mergeLineSegments(d, 1)["contours"][0], [[0, 0, 3, 9]])
    assert_array_equal(mergeLineSegments(d, 0.99)["contours"][0],
                       [[0, 0, 1, 1], [1, 1, 3, 9]])


def test_no_bridge_between_disconnected_runs():
    contour = [[0, 2, 3, 2], [3, 2, 4, 2], [9, 2, 14, 2]]
    result = mergeLineSegments(drawing(contour), 1)
    assert_array_equal(result["contours"][0], [[0, 2, 4, 2], [9, 2, 14, 2]])


def test_remove_duplicates_after_merging_and_preserve_matlab_layout():
    cells = np.empty((1, 3), dtype=object)
    cells[0, 0] = lines([[6, 6], [12, 6], [24, 6]])
    cells[0, 1] = np.array([[24, 6, 6, 6]])
    cells[0, 2] = np.array([[28, 25, 58, 25]])
    d = {"numContours": np.array([[3]]), "contours": cells}
    result = mergeLineSegments(d, 1)
    assert_array_equal(result["numContours"], [[2]])
    assert_array_equal(result["contours"][0, 0], [[24, 6, 6, 6]])
    assert_array_equal(result["contours"][0, 1], [[28, 25, 58, 25]])


def test_duplicate_proximity_is_symmetric_and_strict():
    endpoints = [0, 5, 8, 5]
    sampled = lines([[0, 5], [4, 5], [8, 5]])
    offset = [0, 6, 8, 6]
    for pair in ((endpoints, sampled), (sampled, endpoints), (endpoints, offset)):
        assert removeDuplicatedContours(drawing(*pair))["numContours"] == 2


def test_longest_survives_and_three_duplicates_never_remove_each_other():
    short = [0, 5, 7.5, 5]
    long = [0, 5, 8, 5]
    for copies in ((short, long), (long, short), (long, long, long)):
        result = removeDuplicatedContours(drawing(*copies))
        assert result["numContours"] == 1
        assert_array_equal(result["contours"][0], [long])


def test_empty_drawing_and_empty_contour():
    assert mergeLineSegments(drawing(), 1)["numContours"] == 0
    result = mergeLineSegments(drawing([], [0, 1, 3, 4]), 1)
    assert result["contours"][0].shape == (0, 4)
    assert_array_equal(result["contours"][1], [[0, 1, 3, 4]])


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan])
def test_reject_invalid_thresholds(bad):
    with pytest.raises(ValueError, match="threshParam"):
        mergeLineSegments(drawing(), bad)
