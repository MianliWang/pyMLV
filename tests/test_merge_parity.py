"""Tie-breaking fixtures shared with MLV_toolbox/tests/test_merge_parity.m."""

import numpy as np

from MLVcode.mergeLineSegments import mergeLineSegments


def test_reordered_segments_keep_the_later_contour():
    # Each line starts a separate run. The total is independent of the
    # order of the runs, even when direct floating-point sums disagree.
    ends = np.array([[25, 19], [11, 23], [13, 12], [25, 13], [17, 24],
                     [19, 14], [20, 9], [7, 16], [6, 22]])
    spokes = np.column_stack((np.zeros_like(ends), ends))
    for first, last in [(spokes, spokes[::-1]), (spokes[::-1], spokes)]:
        drawing = {"numContours": 2, "contours": [first, last]}
        out = mergeLineSegments(drawing, 1)
        assert out["numContours"] == 1
        np.testing.assert_array_equal(out["contours"][0], last)
