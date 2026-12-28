"""Geometric checks independent of precomputed MATLAB properties."""

from io import BytesIO
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import loadmat, savemat

from MLVcode.cleanupJunctions import cleanupJunctions, recursive_classes
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.computeCurvature import computeCurvature
from MLVcode.computeJunctionAnglesTypes import computeJunctionAnglesTypes
from MLVcode.computeJunctions import computeJunctions
from MLVcode.computeLength import computeLength
from MLVcode.computeOrientation import computeOrientation
from MLVcode.detectJunctions import detectJunctions
from MLVcode.lineIntersection import lineIntersection
from MLVcode.removeZeroLengthContours import removeZeroLengthContours
from MLVcode.segmentContoursAtJunctions import segmentContoursAtJunctions
from MLVcode.splitLDmiddleSegmentsVsJunctions import splitLDmiddleSegmentsVsJunctions


def test_pair_matrix_can_follow_a_lower_numbered_neighbor():
    pairs = np.zeros((4, 4), dtype=bool)
    pairs[0, 2] = pairs[1, 2] = True
    group, pairs, available = recursive_classes(0, pairs, np.ones(4, dtype=bool))
    assert sorted(group) == [0, 1, 2] and not pairs.any()
    assert_array_equal(available, [False, False, False, True])


def drawing(*contours):
    return {"numContours": len(contours), "contours": list(contours)}


def single_junction(*contours):
    j, = computeJunctions(drawing(*contours))["junctions"]
    return j


@pytest.mark.parametrize("gap, label", [(160 - 1e-10, "Y"), (160, "T"),
                                         (200, "T"), (200 + 1e-10, "Arrow")])
def test_rotating_classification_boundaries(gap, label):
    fixed = dict(position=[32, 32], contourIDs=[0, 1, 2], segmentIDs=[0, 0, 0])
    for rotation in range(180):
        angles = np.deg2rad(np.array([0, gap, 180 + gap / 2]) + rotation)
        lines = [[[32, 32, 32 + 12 * np.cos(a), 32 - 12 * np.sin(a)]] for a in angles]
        result, = computeJunctionAnglesTypes([fixed], drawing(*lines))
        assert result["type"] == label
        assert abs(result["maxAngle"] - gap) < 1e-12


def test_nested_unsigned_segments_and_zero_based_ids():
    # Same row-cell layout returned by scipy.io.loadmat before squeezing.
    cells = np.empty((1, 2), dtype=object)
    cells[0, 0] = np.array([[11, 11, 1, 1]], dtype=np.uint16)
    cells[0, 1] = np.array([[6, 6, 11, 1]], dtype=np.uint16)
    d = {"numContours": np.array([[2]]), "contours": cells}
    with np.errstate(all="raise"):
        assert computeContourProperties(d) is d
        assert_array_equal(lineIntersection(cells[0, 0][0], cells[0, 1][0]), [6, 6])
    assert d["contours"] is cells
    assert cells[0, 0].dtype == np.uint16
    assert_array_equal(d["orientations"][0], [135])
    assert_allclose(d["lengths"][0][0], [np.sqrt(200)])
    assert_allclose(d["contourLengths"], [[np.sqrt(200)], [np.sqrt(50)]])
    j, = d["junctions"]
    assert j["type"] == "T"
    assert j["contourIDs"] == [0, 1]
    assert j["segmentIDs"] == [0, 0]
    assert_allclose(j["position"], [6, 6])
    assert_allclose(np.sort(j["angles"]), [90, 90, 180])


def test_fractional_segments_and_selective_refresh():
    d = drawing([1.2, 1.8, 1.7, 1.3])
    computeContourProperties(d, "Orientation")
    assert "lengths" not in d
    assert_allclose(d["orientations"][0], [45])
    d["contours"][0] = [1.2, 1.8, 1.2, 2.8]
    d["lengths"] = []
    computeContourProperties(d, ["curvature", "junctions"])
    assert_allclose(d["lengths"][0][0], [1])
    assert_array_equal(d["orientations"][0], [270])
    assert_array_equal(d["curvatures"][0], [0])
    with pytest.raises(ValueError, match="Unknown property"):
        computeContourProperties(d, "bogus")


@pytest.mark.parametrize("contours", [
    np.array([1, 1, 4, 5]), np.array([[1, 1, 4, 5]]),
    [[np.array([[1, 1, 4, 5]])]], [np.array([[1, 1, 4, 5]])],
])
def test_single_contour_representations(contours):
    d = computeLength({"numContours": 1, "contours": contours})
    assert_array_equal(d["contourLengths"], [[5]])
    assert_array_equal(d["lengths"][0][0], [5])


def test_squeezed_polyline_and_repeated_vertices():
    lines = np.array([[1, 8, 4, 8], [4, 8, 4, 8], [4, 8, 4, 4]])
    d = computeCurvature({"numContours": 1, "contours": lines})
    assert_array_equal(d["lengths"][0][0], [3, 0, 4])
    assert_array_equal(d["curvatures"][0], [30, 0, 22.5])
    d = computeCurvature(drawing([[0, 1, 1, 2], [1, 2, 2, 1]], [2, 1, 2, 1], []))
    assert_allclose(d["curvatures"][0], np.repeat(90 / np.sqrt(2), 2))
    assert_array_equal(d["curvatures"][1], [0])
    assert d["curvatures"][2].size == 0


def test_positive_subpixel_steps_keep_their_turns_and_indices():
    h = 2.0**-43
    # Tiny first step, repeated point, then a 3-4-5 triangle direction.
    lines = [[-h, 0, 0, 0], [0, 0, 0, 0], [0, 0, 4, 3]]
    turn = np.degrees(np.arctan2(3.0, 4.0))
    d = computeContourProperties(drawing(lines), "curvature")
    assert_array_equal(d["lengths"][0][0], [h, 0, 5])
    assert_allclose(d["curvatures"][0], [turn / h, 0, turn / 5], rtol=2e-15, atol=0)
    # The final step shares the preceding turn but has its own denominator.
    reversed_lines = np.asarray(lines)[::-1, [2, 3, 0, 1]]
    out = computeCurvature(drawing(reversed_lines))
    assert_array_equal(out["curvatures"][0], d["curvatures"][0][::-1])


def test_short_step_turns_span_the_unsigned_half_circle():
    angles = np.linspace(0, 180, 361)
    h = 2.0**-43
    contours = [[[-h, 0, 0, 0], [0, 0, np.cos(a), np.sin(a)]] for a in np.deg2rad(angles)]
    d = computeCurvature(drawing(*contours))
    observed = np.array(d["curvatures"])[:, 0] * h
    assert_allclose(observed, angles, rtol=0, atol=1e-13)
    # Subtracting orientations close to 360 degrees loses this turn entirely.
    d = computeCurvature(drawing([[-h, 0, 0, 0], [0, 0, 1, h * 1e-4]]))
    assert_allclose(d["curvatures"][0][0], np.degrees(1e-4), rtol=2e-15, atol=0)


def test_reject_malformed_segments():
    with pytest.raises(ValueError, match="numContours"):
        computeLength({"numContours": 2, "contours": []})
    with pytest.raises(ValueError, match="four coordinates"):
        computeOrientation(drawing([1, 2, 3]))
    with pytest.raises(ValueError, match="finite"):
        computeJunctions(drawing([1, 2, 3, np.nan]))


def direction(angle):
    theta = np.deg2rad(angle)
    return 10 * np.array([np.cos(theta), -np.sin(theta)])


def test_rotating_perpendicular_t():
    p = np.array([30, 30])
    for theta in range(181):
        u = direction(theta)
        bar = np.r_[p - u, p + u]
        stem = np.r_[p, p + direction(theta + 90)]
        d = {"numContours": np.array([[2]]), "contours": [[bar[None, :], stem[None, :]]]}
        j, = computeJunctions(d)["junctions"]
        assert j["type"] == "T"
        assert abs(j["minAngle"] - 90) < 1e-9, theta
        assert abs(j["maxAngle"] - 180) < 1e-9, theta


def test_oblique_t_invariant_to_line_order_and_reversal():
    p = np.array([30, 30])
    for theta in range(0, 180, 15):
        u = direction(theta)
        bar = np.r_[p - u, p + u]
        stem = np.r_[p, p + direction(theta + 65)]
        for pair in [(bar, stem), (stem, np.roll(bar, 2)), (np.roll(stem, 2), bar)]:
            j = single_junction(*pair)
            assert j["type"] == "T"
            assert_allclose(np.sort(j["angles"]), [65, 115, 180], rtol=0, atol=1e-9)


def test_nearest_endpoint_of_short_ray():
    long = [[10, 10, 20, 10], [10, 10, 5, 2]]
    a = single_junction(*long, [10, 10, 9, 11])
    b = single_junction(*long, [9, 11, 10, 10])
    assert a["type"] == b["type"] == "Y"
    assert_allclose(a["angles"], b["angles"])


def test_adjacent_segment_is_counted_once_without_changing_raw_detections():
    d = drawing([[1, 6, 6, 6], [6, 6, 11, 6]], [6, 6, 6, 11])
    raw_junctions = detectJunctions(d)
    assert len(raw_junctions) == 2
    for raw in raw_junctions:
        j, = computeJunctionAnglesTypes([raw], d)
        assert j["type"] == "T"
        assert sorted(zip(j["contourIDs"], j["segmentIDs"])) == [(0, 0), (0, 1), (1, 0)]
        assert raw["contourIDs"] == [0, 1]
        assert "angles" not in raw
    j, = computeJunctions(d)["junctions"]
    assert_allclose(np.sort(j["angles"]), [90, 90, 180])


def test_multiray_classifications():
    arrow = single_junction([10, 10, 20, 10], [10, 10, 15, 5], [10, 10, 10, 1])
    assert (arrow["type"], arrow["maxAngle"]) == ("Arrow", 270)
    cross = [[1, 6, 11, 6], [6, 1, 6, 11]]
    x = single_junction(*cross)
    assert x["type"] == "X"
    assert_allclose(x["angles"], np.full(4, 90))
    star = single_junction(*cross, [1, 1, 11, 11])
    assert star["type"] == "Star"
    assert len(star["angles"]) == 6
    assert star["angles"].sum() == 360


@pytest.mark.parametrize("contours", [
    [], [[[1, 1, 11, 11], [11, 11, 11, 1], [11, 1, 1, 11]]],
    [[1, 1, 11, 1], [1, 2, 11, 2]], [[1, 1, 11, 1], [11, 1, 11, 11]],
])
def test_empty_self_crossing_parallel_and_bend(contours):
    assert computeContourProperties(drawing(*contours))["junctions"] == []


def test_merge_transitive_neighbors_and_deduplicate_segments():
    raw = [{"position": [x, 1], "contourIDs": ids, "segmentIDs": [0, 0]}
           for x, ids in [(1, [0, 1]), (5, [2, 3]), (3, [3, 4])]]
    for order in permutations(raw):
        j, = cleanupJunctions(order)
        assert j["position"] == [3, 1]
        assert sorted(j["contourIDs"]) == list(range(5))
    assert len(cleanupJunctions(raw, 1.99)) == 3


def test_direct_and_detector_gap_limits():
    a, b = [1, 1, 11, 1], [12.5, 1, 12.5, 11]
    assert_array_equal(lineIntersection(a, b), [12.5, 1])
    assert lineIntersection(a, b, re=0.1) is None
    assert detectJunctions(drawing(a, b)) == []
    assert lineIntersection(a, [2, 1, 4, 1]) is None
    assert lineIntersection(a, [2, 1, 2, 1]) is None
    assert_array_equal(lineIntersection([1, 10, 11, 10], [12, 11, 12, 21], ae=1), [12, 10])


@pytest.mark.parametrize("ae,re", [(0, 0), (0.25, 0.1), (1, 0.3), (2, 0.05), (4, 0.5)])
def test_detector_matches_exhaustive_scan_including_order(ae, re):
    rng = np.random.default_rng(173)
    contours = [rng.uniform(5, 100, (k, 4)) for k in range(1, 9)]
    contours.extend([np.array([[1, 10, 11, 10], [11, 10, 19, 18]]),
                     np.array([[12, 11, 12, 21]]), np.array([[4, 9, 4.5, 9.5]]),
                     np.array([[2, 2, 2, 2]])])
    lines = [(c, s, line) for c, segments in enumerate(contours)
             if np.linalg.norm(segments[:, :2] - segments[:, 2:], axis=1).sum() >= ae
             for s, line in enumerate(segments)]
    expected = []
    for c, s, line in lines:
        for d, t, ref in lines:
            if d > c:
                pos = lineIntersection(line, ref, re, ae)
                if pos is not None:
                    expected.append({"position": pos.tolist(), "contourIDs": [c, d],
                                     "segmentIDs": [s, t]})
    assert detectJunctions(drawing(*contours), ae, re) == expected


def test_remove_empty_contours_and_clear_stale_properties():
    d = drawing([], [1, 2, 3, 4], [[3, 3, 3, 3], [3, 3, 3, 3]])
    d.update(originalImage="fixture", contourLengths=np.ones((3, 1)), imsize=[6, 6])
    out, removed = removeZeroLengthContours(d)
    assert_array_equal(removed, [0, 2])
    assert out["numContours"] == 1
    assert out["originalImage"] == "fixture"
    assert out["imsize"] == [6, 6]
    assert "contourLengths" not in out
    assert_array_equal(out["contours"][0], [[1, 2, 3, 4]])


def test_segment_polyline_at_vertex_and_multiple_crossings():
    d = drawing([[1, 10, 9, 10], [9, 10, 26, 10]], [20, 10, 20, 15],
                [9, 10, 9, 15], [14, 10, 14, 15])
    cuts = segmentContoursAtJunctions(d)
    assert "junctions" not in d
    lengths = computeLength(cuts)["contourLengths"].ravel()
    assert_array_equal(lengths, [8, 5, 6, 6, 5, 5, 5])
    assert_array_equal(cuts["contours"][1], [[9, 10, 14, 10]])
    assert_array_equal(cuts["contours"][2], [[14, 10, 20, 10]])


def test_segment_at_supplied_zero_based_junctions_and_preserve_layout():
    d = {"numContours": np.array([[1]]), "contours": [[np.array([[1, 1, 9, 1]])]],
         "junctions": [{"contourIDs": [0], "segmentIDs": [0], "position": [6, 1]}]}
    out = segmentContoursAtJunctions(d)
    assert_array_equal(out["numContours"], [[2]])
    assert_array_equal(out["contours"][0][0], [[1, 1, 6, 1]])
    assert_array_equal(out["contours"][0][1], [[6, 1, 9, 1]])
    assert "junctions" not in out


@pytest.mark.parametrize("knots", [[1, 3, 9], [1, 3, 7, 9], [1, 2, 3, 4, 9],
                                   [1, 9], [1, 3, 3, 7, 9]])
def test_middle_and_end_quarters_at_vertices_and_inside_segments(knots):
    d = drawing([[a, 1, b, 1] for a, b in zip(knots, knots[1:])], [2, 2, 2, 2])
    middle, ends = splitLDmiddleSegmentsVsJunctions(d)
    assert_array_equal(computeLength(middle)["contourLengths"], [[4]])
    assert_array_equal(computeLength(ends)["contourLengths"], [[2], [2]])
    assert_allclose(middle["contours"][0][0, :2], [3, 1])
    assert_allclose(middle["contours"][0][-1, 2:], [7, 1])
    for result in middle, ends:
        assert all(np.all(x > 0) for x in result["lengths"][0])


def test_middle_and_end_quarters_split_after_junctions():
    d = drawing([1, 10, 19, 10], [10, 10, 10, 19])
    middle, ends = splitLDmiddleSegmentsVsJunctions(d)
    assert_array_equal(computeLength(middle)["contourLengths"], np.full((3, 1), 4.5))
    assert_array_equal(computeLength(ends)["contourLengths"], np.full((6, 1), 2.25))


def test_recompute_one_based_junctions_from_mat_file():
    cells = np.empty((1, 2), dtype=object)
    cells[0, 0] = np.array([[1, 10, 19, 10]])
    cells[0, 1] = np.array([[10, 10, 10, 19]])
    old = {"contourIDs": [1, 2], "segmentIDs": [1, 1], "position": [10, 10]}
    buffer = BytesIO()
    savemat(buffer, {"d": {"numContours": 2, "contours": cells, "junctions": old}})
    buffer.seek(0)
    d = loadmat(buffer, simplify_cells=True)["d"]
    out = segmentContoursAtJunctions(d)
    assert_array_equal(computeLength(out)["contourLengths"], np.full((3, 1), 9))
    assert_array_equal(d["junctions"]["contourIDs"], [1, 2])


def test_user_supplied_index_arrays_for_python_drawing():
    d = drawing([10, 10, 1, 10])
    d["junctions"] = [{"contourIDs": np.array([0]), "segmentIDs": np.array([0]),
                       "position": [4, 10]}]
    out = segmentContoursAtJunctions(d)
    assert_array_equal(computeLength(out)["contourLengths"], [[6], [3]])


def test_large_uint16_segment_still_participates_in_a_t():
    # Squaring 512 in uint16 wraps to zero, so an old length test
    # discarded an entire vertical stem in Snodgrass drawing 57.
    bar = np.array([[10, 520, 70, 520]], dtype=np.uint16)
    stem = np.array([[40, 8, 40, 520]], dtype=np.uint16)
    d = {"numContours": np.array([[2]]), "contours": [[bar, stem]]}
    computeJunctions(d)
    assert_array_equal(d["contourLengths"], [[60], [512]])
    j, = d["junctions"]
    assert j["type"] == "T"
    assert j["minAngle"] == 90
