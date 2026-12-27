"""Numerical regressions against hand-computed examples from the MATLAB suite."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import savemat

from MLVcode.allLDHistogramsToTable import allLDHistogramsToTable
from MLVcode.averageProperty import averageProperty
from MLVcode.getContourPropertiesStats import getContourPropertiesStats
from MLVcode.getCurvatureStats import getCurvatureStats
from MLVcode.getHorizontalVerticalStats import getHorizontalVerticalStats
from MLVcode.getJunctionStats import getJunctionStats
from MLVcode.getLengthStats import getLengthStats
from MLVcode.getMATpropertyStats import getMATpropertyStats
from MLVcode.getOrientationStats import getOrientationStats
from MLVcode.histogramToTable import histogramToTable
from MLVcode.predictContoursByStatsModel import predictContoursByStatsModel
from MLVcode.saveSceneLDsToTable import saveSceneLDsToTable
from MLVcode.splitLDbyHistogramWeights import splitLDbyHistogramWeights
from MLVcode.splitLDbyProperties import splitLDbyProperties
from MLVcode.splitLDbyStatsModel import splitLDbyStatsModel


ALL = ["orientation", "horver", "length", "curvature", "junctions"]
CATEGORIES = ["beaches", "cities", "forests", "highways", "mountains", "offices"]


@pytest.fixture
def lines():
    # Cache an empty junction list to test statistics independently of detection.
    return dict(numContours=np.array([[2]]), imsize=np.array([[20, 20]]),
                contours=[[np.array([[2, 3, 15, 3]]), np.array([[11, 1, 11, 5]])]],
                junctions=[])


def test_aggregate_and_normalization(lines):
    ld, hist, bins, names = getContourPropertiesStats(lines, ALL)
    assert names == ["ori", "horver", "len", "curv", "juncType", "juncAngle"]
    assert list(map(len, hist)) == list(map(len, bins)) == [8, 8, 8, 8, 5, 8]
    assert_array_equal(hist[0], [13, 0, 0, 0, 4, 0, 0, 0])
    assert_array_equal(hist[1], [4, 0, 0, 0, 0, 0, 0, 13])
    assert_array_equal(hist[3], [17, 0, 0, 0, 0, 0, 0, 0])
    assert_allclose([h.sum() for h in hist], [17, 17, 17, 17, 0, 0])
    assert_array_equal(ld["normJunctionContourHistograms"], np.zeros((2, 5)))
    for prop in ["Orientation", "Curvature", "Length"]:
        assert_allclose(ld[f"norm{prop}Histograms"].sum(axis=1), [10000, 10000])
        assert_allclose(ld[f"normSum{prop}Histogram"].sum(), 10000)
    assert_array_equal(ld["normOrientstionHistograms"], ld["normOrientationHistograms"])
    assert_array_equal(ld["lengthHistogram"], ld["lengthHistograms"])


@pytest.mark.parametrize("count", [1, 2, 3, 7, np.uint8(8), 11, 32])
def test_bins_and_reversed_horizontal(lines, count):
    lines["contours"][0][0] = np.array([[15, 3, 2, 3]])
    for fn in (getHorizontalVerticalStats, getOrientationStats, getLengthStats, getCurvatureStats):
        _, hist, bins, _ = fn(lines, count)
        assert len(hist) == len(bins) == count
        assert hist.sum() == 17
    hv = lines["sumHorVerHistogram"]
    if count > 1:
        assert (hv[0], hv[-1]) == (4, 13)
    _, hist, bins, _ = getJunctionStats(lines, count, ["X", "T"])
    assert list(map(len, hist)) == list(map(len, bins)) == [2, count]
    assert_array_equal(hist[0], np.zeros(2))
    assert_array_equal(hist[1], np.zeros(count))


def test_zero_based_junctions_angle_ties_and_filter():
    ld = dict(numContours=3, contourLengths=np.array([[10, 20, 0]]), junctions=[
        dict(type="T", contourIDs=[0, 1], minAngle=0),
        dict(type="X", contourIDs=[1, 2], minAngle=90),
        dict(type="T", contourIDs=[1, 1], minAngle=120),
    ])
    _, hist, _, _ = getJunctionStats(ld, 8, "T")
    assert_array_equal(hist[0], [2])
    assert_array_equal(hist[1], [1, 0, 0, 0, 0, 1, 0, 1])
    assert_array_equal(ld["junctionContourHistograms"], [[1], [3], [0]])
    assert_allclose(ld["normJunctionContourHistograms"], [[1000], [1500], [0]])
    assert_allclose(averageProperty(ld, "junctions"), 20000 / 30)
    _, hist, _, _ = getJunctionStats(ld, 1, ["X", "T"])
    assert_array_equal(hist[0], [1, 2])
    assert_array_equal(hist[1], [3])
    ld["junctions"][0]["contourIDs"] = [-1, 0]
    with pytest.raises(ValueError):
        getJunctionStats(ld)


def test_roundoff_near_junction_bin_edge_preserves_measured_angles():
    # The two central inputs were observed for Snodgrass drawing 27,
    # junction 52, on separate math libraries.
    angles = [90 - np.spacing(360.), 90 + np.spacing(360.),
              90.000000000000227, 90.000000000000242, 90 + 2e-12, 90 + 1e-10]
    d = dict(numContours=2, contourLengths=[10, 20], junctions=[
        dict(type="T", contourIDs=[0, 1], minAngle=x) for x in angles])
    _, hist, _, _ = getJunctionStats(d)
    assert_array_equal(hist[1], [0, 0, 0, 0, 0, 4, 2, 0])
    assert [j["minAngle"] for j in d["junctions"]] == angles


def test_diagonal_t_from_geometry():
    # The two diagonals have equal horizontal and vertical components.
    ld = dict(numContours=2, contours=[[1, 1, 11, 11], [6, 6, 11, 1]])
    _, hist, _, _ = getContourPropertiesStats(ld, ["horver", "junctions"])
    assert_allclose(hist[0], [0, 0, 0, 0, 15 * np.sqrt(2), 0, 0, 0])
    assert_array_equal(hist[1], [1, 0, 0, 0, 0])
    assert_array_equal(hist[2], [0, 0, 0, 0, 0, 1, 0, 0])


def test_axial_wrap_and_exact_edges():
    ld = dict(numContours=1, orientations=[0, 22.5, 157.5, 180, 337.5],
              lengths=[[np.array([1, 2, 3, 4, 5])]], contourLengths=[15])
    _, hist, bins, _ = getOrientationStats(ld, 4)
    assert_array_equal(bins, [0, 45, 90, 135])
    assert_array_equal(hist, [13, 2, 0, 0])


def test_whole_length_and_weighted_curvature():
    ld = dict(numContours=1, contours=[np.array([[1, 1, 5, 1], [5, 1, 5, 4]])],
              curvatures=[np.array([[0], [3]])])
    assert_array_equal(getLengthStats(ld, 2, [0, 15])[1], [0, 7])
    assert_array_equal(getCurvatureStats(ld, 2, [0, 15])[1], [4, 3])
    _, hist, bins, _ = getCurvatureStats(ld, 3, [0, 0])
    assert_array_equal(hist, [0, 0, 7])
    assert_array_equal(bins, [0, 0, 0])
    assert_allclose(averageProperty(ld, "curvature"), 9 / 7)


def test_repeated_vertex_does_not_bias_average():
    ld = dict(numContours=1, lengths=[np.array([0, 2])], contourLengths=[2],
              curvatures=[np.inf, 3])
    with np.errstate(all="raise"):
        assert averageProperty(ld, "curvature") == 3


def test_average_orientation_uses_both_coordinates(lines):
    lines["contours"][0][0] = np.array([[15, 3, 2, 3]], dtype=np.uint16)
    assert_allclose(averageProperty(lines, "orientation"), np.degrees(np.arctan2(4, 13)))
    assert_allclose(averageProperty(lines, "length"), 8.5)
    lines["parallelism_allScores"] = [0.3, 0.7]
    assert averageProperty(lines, "parallelism") == 0.5


@pytest.mark.parametrize("layout", ["list", "nested", "cells"])
def test_mat_scores_ignore_nonfinite_values(lines, layout):
    scores = [np.array([np.nan, 0.125, 0.5, 0.99, np.inf]), np.array([np.nan, np.nan])]
    if layout == "nested":
        scores = [scores]
    elif layout == "cells":
        scores = np.asarray(scores, dtype=object)[None, :]
    lines["mirror"] = scores
    ld, hist, bins, name = getMATpropertyStats(lines, "mirror", 4)
    assert name == "mir"
    assert_array_equal(bins, [0.125, 0.375, 0.625, 0.875])
    assert_array_equal(hist, [1, 1, 0, 1])
    assert_array_equal(ld["mirrorHistograms"][1], np.zeros(4))
    assert_allclose(ld["mirrorNormSumHistogram"].sum(), 30000 / 17)
    assert_array_equal(getMATpropertyStats(ld, "mirror", 1)[1], [3])


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_degenerate(n):
    ld = dict(numContours=n, contours=[np.array([[1, 1, 1, 1]])] * n,
              imsize=[1, 1], junctions=[], mirror=[np.nan] * n)
    with np.errstate(all="raise"):
        _, hist, bins, _ = getContourPropertiesStats(ld, ALL)
        assert_array_equal(bins[2], np.full(8, 2))
        assert all(h.sum() == 0 for h in hist)
        getMATpropertyStats(ld, "mirror")
        for field in ("normLengthHistograms", "normOrientationHistograms",
                      "normCurvatureHistograms", "mirrorNormHistograms"):
            assert_array_equal(ld[field], np.zeros((n, 8)))
        for field in ("normSumLengthHistogram", "normSumOrientationHistogram",
                      "normSumCurvatureHistogram", "mirrorNormSumHistogram"):
            assert_array_equal(ld[field], np.zeros(8))


def test_argument_order_and_validation(lines):
    python = getContourPropertiesStats(lines, [0, 15], "length")
    matlab = getContourPropertiesStats(lines, "length", [0, 15])
    assert_array_equal(python[1], matlab[1])
    assert python[3] == ["len"]
    assert getContourPropertiesStats(lines, whichStats="HORVER")[3] == ["horver"]
    with pytest.raises(ValueError):
        getContourPropertiesStats(lines, whichStats="invalid")
    for count in [0, -1, 1.5, True]:
        with pytest.raises(ValueError):
            getOrientationStats(lines, count)
    for bounds in ([2, 1], [-1, 3], [1], [0, np.nan], [0, np.inf]):
        with pytest.raises(ValueError):
            getLengthStats(lines, 8, bounds)


def test_table_shapes_and_labels(lines):
    getContourPropertiesStats(lines)
    fields = ["junctionTypeHistogram", "junctionAngleHistogram"]
    names = ["juncType", "juncAngle"]
    for drawings in ([lines], [lines, lines], np.array([[lines], [lines]])):
        table = allLDHistogramsToTable(drawings, fields, names)
        assert table.shape == (len(drawings), 13)
        assert (table[["juncType_Star", "juncAngle_8"]] == 0).all().all()
    assert allLDHistogramsToTable([], fields, names).empty
    table = histogramToTable([1, 2], "ori", np.array([0.0, 90.0]))
    assert list(table.columns) == ["ori_0", "ori_90"]
    assert histogramToTable(1, "juncType", "T").at[0, "juncType_T"] == 1
    with pytest.raises(ValueError):
        histogramToTable([1, 2], "ori", ["one"])
    with pytest.raises(ValueError):
        allLDHistogramsToTable(lines, fields, names[:1])
    with pytest.raises(ValueError):
        allLDHistogramsToTable(lines, ["lengthHistograms", "sumLengthHistogram"], names)


@pytest.mark.parametrize("source", ["mat", "npy"])
def test_scene_csv_roundtrip(tmp_path, lines, source):
    output = tmp_path / "table.csv"
    for name in CATEGORIES:
        lines["originalImage"] = name + ".jpg"
        if source == "mat":
            # Real MATLAB cell layout plus stale cache, which the loader must drop.
            cells = np.empty((1, 2), dtype=object)
            cells[0, :] = lines["contours"][0]
            drawing = dict(lines, contours=cells, orientations=[0, 0])
            savemat(tmp_path / f"{name}_vecLD.mat", {"vecLD": drawing})
        else:
            np.save(tmp_path / f"vecLD_{name}.npy", [lines])
    if source == "npy":
        with pytest.raises(ValueError, match="trust_npy"):
            saveSceneLDsToTable(output, data_dir=tmp_path)
    table, drawings = saveSceneLDsToTable(output, data_dir=tmp_path, trust_npy=source == "npy")
    assert table.shape == (6, 46)
    assert len(drawings) == 6
    assert list(table.ImageName) == [name + ".jpg" for name in CATEGORIES]
    assert (table.horver_1 == 4).all() and (table.horver_8 == 13).all()
    pd.testing.assert_frame_equal(pd.read_csv(output), table, check_dtype=False)


def _horizontal_lines(lengths):
    contours = [np.array([[1, 4 * i, 1 + length, 4 * i]]) for i, length in enumerate(lengths, 1)]
    return dict(numContours=len(lengths), contours=contours, imsize=[40, 40], lineMethod="test")


def _row_ids(drawing):
    return [int(c[0, 1]) // 4 for c in drawing["contours"]]


@pytest.mark.parametrize("lengths", [[2, 2, 2, 2], [2, 3, 9], [1, 2, 3, 4], [8], []])
def test_whole_contour_budget(lengths):
    ld = _horizontal_lines(lengths)
    getLengthStats(ld)
    for fraction in (0, 0.2, 0.5, 0.8, 1):
        top, bottom = splitLDbyProperties(ld, "length", fraction)
        hi, lo = splitLDbyHistogramWeights(ld, "length", fraction, [np.ones((8, 1))])
        assert _row_ids(top) == _row_ids(hi)
        assert _row_ids(bottom) == _row_ids(lo)
        for drawing in [top, bottom]:
            assert drawing["contourLengths"].sum() <= fraction * sum(lengths)
            assert len(drawing["orientations"]) == drawing["numContours"]
        if fraction <= 0.5:
            assert set(_row_ids(top)).isdisjoint(_row_ids(bottom))
        if fraction == 0.5 and lengths == [2, 2, 2, 2]:
            assert _row_ids(top) == [3, 4] and _row_ids(bottom) == [1, 2]
        if fraction == 0.5 and lengths == [2, 3, 9]:
            assert _row_ids(top) == [] and _row_ids(bottom) == [1, 2]


def test_split_by_multiple_properties_and_nonuniform_bin_weights():
    ld = _horizontal_lines([2, 2, 2, 2])
    ld.update(mirrorMeans=[1, 0, 0.3, 0.7], curvatures=[1, 3, 2, 4])
    top, bottom = splitLDbyProperties(ld, ["mirror", "curvature"], 0.5, [2, -1])
    assert _row_ids(top) == [4, 1]
    assert _row_ids(bottom) == [2, 3]
    ld.update(orientationHistograms=[[2, 0], [0, 2], [1, 1], [2, 0]],
              junctionContourHistograms=[[0], [3], [0], [1]])
    top, bottom = splitLDbyHistogramWeights(
        ld, ["orientation", "junctions"], 0.5, [[1, -1], [0.5]])
    assert _row_ids(top) == [1, 4]
    assert _row_ids(bottom) == [2, 3]


def test_split_orientation_and_nested_layout(lines):
    top, bottom = splitLDbyProperties(lines, "orientation", 0.8)
    assert_array_equal(top["numContours"], [[1]])
    assert_array_equal(top["contours"][0][0], lines["contours"][0][0])
    assert_array_equal(bottom["contours"][0][0], lines["contours"][0][1])
    assert not np.shares_memory(top["contours"][0][0], lines["contours"][0][0])


def test_stats_model_selects_columns_in_training_order():
    from sklearn.linear_model import LinearRegression

    ld = _horizontal_lines([2, 2, 2, 2])
    ld.update(normJunctionContourHistograms=[[0, 3], [2, 1], [0, 2], [1, 0]],
              junctionTypeBins=["T", "X"],
              normOrientationHistograms=[[4, 0], [3, 1], [0, 4], [1, 3]])
    training = pd.DataFrame({"ori_2": [0, 1, 4, 3], "juncType_X": [3, 1, 2, 0],
                             "ori_1": [4, 3, 0, 1]})
    scores = training.ori_2 + 2 * training.juncType_X
    model = LinearRegression().fit(training, scores)
    assert_allclose(predictContoursByStatsModel(ld, model), [6, 3, 8, 3])
    top, bottom = splitLDbyStatsModel(ld, model, 0.5)
    assert _row_ids(top) == [1, 3]
    assert sorted(_row_ids(bottom)) == [2, 4]
    assert predictContoursByStatsModel(_horizontal_lines([]), model).size == 0
    with pytest.raises(ValueError, match="named"):
        predictContoursByStatsModel(ld, object())


def test_random_split_and_junction_order():
    ld = _horizontal_lines([2, 2, 2, 2])
    ld["junctionContourHistograms"] = [[1, 0], [1, 2], [0, 2], [0, 0]]
    top, bottom = splitLDbyProperties(ld, "junctions")
    assert _row_ids(top) == [3, 2]
    assert _row_ids(bottom) == [4, 1]
    top, bottom = splitLDbyProperties(ld, "random")
    assert len(top["contours"]) == len(bottom["contours"]) == 2
    assert sorted(_row_ids(top) + _row_ids(bottom)) == [1, 2, 3, 4]


def test_split_validates_inputs(lines):
    getLengthStats(lines)
    for fraction in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="fraction"):
            splitLDbyProperties(lines, "length", fraction)
    with pytest.raises(ValueError, match="weight"):
        splitLDbyProperties(lines, ["length", "orientation"], 0.5, [1])
    with pytest.raises(ValueError, match="weight"):
        splitLDbyHistogramWeights(lines, "length", 0.5, [[1, 2]])
