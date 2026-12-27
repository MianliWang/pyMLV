"""Headless plots and numerical checks for the feature density maps."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from MLVcode.computeColorIndex import computeColorIndex
from MLVcode.drawAllProperties import drawAllProperties
from MLVcode.drawContoursByStatsModel import drawContoursByStatsModel
from MLVcode.drawJunctions import drawJunctions
from MLVcode.drawLinedrawing import drawLinedrawing
from MLVcode.drawLinedrawingProperty import drawLinedrawingProperty
from MLVcode.drawMATproperty import drawMATproperty
from MLVcode.generateFeatureDensityMap import generateFeatureDensityMap


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _drawing():
    return {
        "numContours": np.array([[2]]), "imsize": np.array([[21, 13]]),
        "originalImage": "example.png",
        "contours": [[np.array([[1, 2, 7, 2], [11, 3, 11, 7]]),
                      np.array([[3, 8, 9, 8]])]],
        "junctions": [{"type": "T", "position": [3, 2]}, {"type": "X", "position": [9, 8]}],
    }


def test_color_indices_match_the_segment_and_contour_counts():
    drawing = _drawing()
    indices, cmap = computeColorIndex(drawing, "Length")
    assert [row.tolist() for row in indices] == [[256, 256], [1]]
    assert cmap.N == 256
    indices, _ = computeColorIndex(drawing, "orientation")
    assert [row.tolist() for row in indices] == [[1, 129], [1]]
    drawing["curvatures"] = [np.array([1.0, 1.1]), 1.0]
    indices, _ = computeColorIndex(drawing, "curvature")
    assert [row.tolist() for row in indices] == [[1, 256], [1]]
    assert "lengths" not in drawing and "orientations" not in drawing


@pytest.mark.parametrize("name", ["length", "curvature"])
def test_constant_and_empty_ranges(name):
    drawing = _drawing()
    drawing.update(contourLengths=[[7], [7]], curvatures=[[0, 0], 0])
    indices, _ = computeColorIndex(drawing, name)
    np.testing.assert_array_equal(np.concatenate(indices), [1, 1, 1])
    empty = {"numContours": 0, "contours": [], "imsize": [8, 4]}
    assert computeColorIndex(empty, name)[0] == []
    assert not generateFeatureDensityMap(empty, name).any()
    drawLinedrawingProperty(empty, name).figure.canvas.draw()


def test_density_rasterizes_independent_segments_and_keeps_axis_order():
    drawing = _drawing()
    lengths = generateFeatureDensityMap(drawing, "length")
    assert lengths.shape == (13, 21)
    assert lengths[2, 7] == lengths[7, 11] == 10
    assert lengths[8, 3] == 6
    assert np.count_nonzero(lengths) == 7 + 5 + 7
    directions = generateFeatureDensityMap(drawing, "orientation")
    assert directions[7, 11] == 90
    assert directions[2, 2] == 0
    turns = generateFeatureDensityMap(drawing, "Curvature")
    assert turns[2, 3] == 90 / 6
    assert turns[5, 11] == 90 / 4
    assert turns[8, 3] == 0


def test_orientation_smoothing_averages_axial_angles_across_the_wrap():
    drawing = {"numContours": 2, "imsize": [20, 9],
               "contours": [[2, 3, 17, 3], [2, 5, 17, 5]],
               "orientations": [179.0, 1.0]}
    density = generateFeatureDensityMap(drawing, "orientation", 1)
    assert density[4, 10] == pytest.approx(0, abs=1e-5)
    assert 179 <= density[3, 10] < 180
    assert 0 < density[5, 10] <= 1
    assert density[0, 10] == 0


def test_junction_selection_clipping_and_gaussian_radius():
    drawing = _drawing()
    drawing["junctions"].append({"type": "Y", "position": [-1, 20]})
    raw = generateFeatureDensityMap(drawing, "junctions", junctionTypes="Y")
    assert raw.sum() == raw[12, 0] == 1
    blurred = generateFeatureDensityMap(drawing, "junctions", 1, ["X"])
    assert np.count_nonzero(blurred) == 25
    assert blurred.sum() == pytest.approx(1)
    assert np.argmax(blurred) == 8 * 21 + 9
    drawing["junctions"] = []
    assert not generateFeatureDensityMap(drawing, "junctions").any()


def test_mat_density_and_scatter_share_pixel_coordinates_and_scale():
    drawing = _drawing()
    drawing.update(mirror_allX=[[4, 8]], mirror_allY=[[2, 8]], mirror_allScores=[[0.2, 0.8]])
    density = generateFeatureDensityMap(drawing, "mirror")
    np.testing.assert_allclose(density[[2, 8], [4, 8]], [0.2, 0.8])
    ax = drawMATproperty(drawing, "mirror")
    ax.figure.canvas.draw()
    np.testing.assert_array_equal(ax.collections[-1].get_offsets(), [[4, 2], [8, 8]])
    assert ax.collections[-1].get_clim() == (0, 1)
    drawing["mirror_allX"] = [-1, 8]
    with pytest.raises(ValueError, match="outside"):
        generateFeatureDensityMap(drawing, "mirror")


def test_drawing_honors_existing_axes_and_endpoint_colors():
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    assert drawLinedrawing(_drawing(), ax=left) is left
    assert drawLinedrawingProperty(_drawing(), "length", ax=right) is right
    fig.canvas.draw()
    assert len(plt.get_fignums()) == 1
    assert left.yaxis_inverted() and right.yaxis_inverted()
    assert left.get_title() == "Original - example.png"
    assert len(left.collections[0].get_segments()) == 3
    np.testing.assert_array_equal(left.collections[0].get_segments()[1], [[11, 3], [11, 7]])
    np.testing.assert_allclose(right.collections[0].get_colors(), plt.get_cmap("jet")([255, 255, 0]))


def test_junction_legend_and_custom_filter():
    ax = drawJunctions(_drawing(), types="X", colors=[[1, 0, 0]])
    ax.figure.canvas.draw()
    assert [text.get_text() for text in ax.legend_.get_texts()] == ["X"]
    np.testing.assert_array_equal(ax.collections[-1].get_offsets(), [[9, 8]])
    np.testing.assert_array_equal(ax.collections[-1].get_facecolors(), [[1, 0, 0, 1]])
    assert drawJunctions([], ax=ax) is ax


def test_subplot_and_separate_modes_return_the_figures_without_showing(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Drawing called show()"))
    drawing = _drawing()
    for name in ("mirror", "parallelism", "separation"):
        drawing[name + "_allX"] = [4]
        drawing[name + "_allY"] = [2]
        drawing[name + "_allScores"] = [0.5]
    fig = drawAllProperties(drawing)
    fig.canvas.draw()
    assert plt.get_fignums() == [fig.number]
    assert [ax.get_title() for ax in fig.axes if ax.get_title()] == [
        "Original - example.png", "Length", "Orientation", "Curvature", "Junctions",
        "Mirror", "Parallelism", "Separation"]
    separate = drawAllProperties(drawing, "separate", ["Original", "Length"])
    assert len(separate) == 2 and len(plt.get_fignums()) == 3
    assert [len(f.axes) for f in separate] == [1, 2]
    with pytest.raises(ValueError, match="mode"):
        drawAllProperties(drawing, "unsupported")


def test_model_plot_handles_constant_predictions_and_no_colorbar():
    class ConstantScore:
        feature_names_in_ = ["len_1"]

        def predict(self, table):
            return np.full(len(table), 2.0)

    drawing = _drawing()
    drawing["normLengthHistograms"] = np.array([[1.0], [2.0]])
    ax = drawContoursByStatsModel(drawing, ConstantScore())
    ax.figure.canvas.draw()
    assert len(ax.collections[0].get_segments()) == 3
    assert len(ax.figure.axes) == 2
    np.testing.assert_allclose(ax.figure.axes[1].get_yticks(), [2.0])
    no_bar = drawContoursByStatsModel(drawing, ConstantScore(), includeColorbar=False)
    assert len(no_bar.figure.axes) == 1
