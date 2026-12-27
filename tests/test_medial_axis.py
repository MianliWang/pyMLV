"""Fixed masks and analytic checks for the medial-axis pipeline."""

import numpy as np
import pytest
from scipy.io import loadmat

from MLVcode.bwdist import bwdist
from MLVcode.computeAllMATfromVecLD import computeAllMATfromVecLD
from MLVcode.computeAllMATproperties import computeAllMATproperties
from MLVcode.computeAOF import computeAOF
from MLVcode.computeGradientVectorField import computeGradientVectorField
from MLVcode.computeMAT import computeMAT
from MLVcode.computeMATpropertyPerBranch import computeMATpropertyPerBranch
from MLVcode.extract2DSkeletonFromBinaryImage import extract2DSkeletonFromBinaryImage
from MLVcode.getBranchDerivative import getBranchDerivative
from MLVcode.mapMATtoContour import getIntersectionTangents, mapMATtoContour
from MLVcode.MATpropertiesToContours import MATpropertiesToContours
from MLVcode.renderLinedrawing import renderLinedrawing
from MLVcode.sample_sphere_2D import sample_sphere_2D
from MLVcode.traceSkeleton import traceSkeleton
from MLVcode.getOuterBoundary import getOuterBoundary
from MLVcode.InitializeNeighborhoods import InitializeNeighborhoods
from MLVcode.is_outer_border_point import is_outer_border_point
from MLVcode.unique import unique1D, unique2D, unique3D


def test_scalar_boundary_agrees_at_image_frame():
    mask = np.random.default_rng(731).integers(0, 2, size=(11, 15))
    offsets = InitializeNeighborhoods()
    _, expected = getOuterBoundary(mask, 0)
    for i, j in np.ndindex(mask.shape):
        assert is_outer_border_point(mask, i, j, offsets, 0) == expected[i, j]


def test_unique_helpers_are_quiet_and_distinguish_rows(capsys):
    image = np.array([[[0, 1], [1, 0]], [[1, 1], [0, 1]]])
    rows, counts = unique2D(image.reshape(-1, 2))
    np.testing.assert_equal(rows, [[0, 1], [1, 0], [1, 1]])
    np.testing.assert_equal(counts, [2, 1, 1])
    np.testing.assert_equal(unique3D(image), unique1D(image.ravel()))
    assert not capsys.readouterr().out


def _drawing():
    return {"numContours": 2, "imsize": [48, 25],
            "contours": [[3, 6, 44, 6], [3, 18, 44, 18]]}


def test_signed_distances_and_row_major_indices():
    image = np.ones((11, 17), dtype=bool)
    image[3:8, 6:11] = False
    distance, indices = computeGradientVectorField(image)
    assert distance[5, 8] == -2
    assert distance[3, 6] == 0
    assert distance[0, 2] == 5
    assert indices[0, 2] == indices[3, 6] == 3 * 17 + 6
    assert np.sum(~image) == 25
    empty_distance, missing = bwdist(np.zeros((2, 3)))
    assert np.all(np.isposinf(empty_distance))
    assert np.all(missing == -1)


def test_sampling_and_validation():
    points = sample_sphere_2D(4)
    np.testing.assert_allclose(points, [[1, 0], [0, 1], [-1, 0], [0, -1]], atol=1e-15)
    with pytest.raises(ValueError, match="positive integer"):
        sample_sphere_2D(0)
    with pytest.raises(ValueError, match="threshold_angle"):
        computeMAT(np.ones((9, 9)), threshold_angle=-1)
    with pytest.raises(ValueError, match="2-D"):
        computeMAT(np.zeros((8, 8, 2)))


@pytest.mark.parametrize("radius", [1, 2])
def test_flux_against_scalar_reference(radius):
    # Direct evaluation of the MATLAB equation at one-based pixel centers.
    mask = np.zeros((11, 14), dtype=bool)
    mask[2, 4:11] = True
    mask[8, 2:10] = True
    distances, indices = bwdist(mask)
    normals = np.array([[1, 0], [0, -1], [-0.6, 0.8], [0.8, 0.6]])
    expected = np.zeros_like(distances)
    for i in range(1 + radius, mask.shape[0] - radius):
        for j in range(1 + radius, mask.shape[1] - radius):
            for normal in normals:
                sample = [i, j] + radius * normal + 0.5
                cell = tuple(np.floor(sample).astype(int) - 1)
                nearest = np.unravel_index(indices[cell], mask.shape)
                vector = np.array(nearest) + 1 - sample
                expected[i - 1, j - 1] += vector @ normal / np.linalg.norm(vector)
    actual = computeAOF(distances, indices, normals, radius)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_parallel_lines_have_a_centered_axis_and_preserve_raw_flux(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = renderLinedrawing(_drawing())
    assert image.shape == (25, 48)
    assert np.sum(~image) == 84
    mat, flux, skeleton, distances = computeMAT(image)
    assert not list(tmp_path.iterdir())
    assert np.all(skeleton[12, 8:40])
    assert not np.any(skeleton[[11, 13], 8:40])
    assert np.all(distances[12, 8:40] == 6)
    assert flux[12, 20] > 18
    assert np.any(flux < 0)
    _, _, _, boundary = extract2DSkeletonFromBinaryImage(image, 0.3)
    np.testing.assert_array_equal(boundary, image)
    rgb = np.repeat(image[:, :, None], 3, axis=2).astype(np.uint8) * 255
    rgb_mat = computeMAT(rgb, save_path=tmp_path / "explicit.mat")[0]
    saved = loadmat(tmp_path / "explicit.mat")
    for key in mat:
        np.testing.assert_array_equal(rgb_mat[key], mat[key])
        np.testing.assert_array_equal(saved[key], mat[key])


@pytest.mark.parametrize("background", [False, True])
def test_uniform_mask_has_no_branches(background):
    image = np.full((9, 13), background)
    mat, flux, skeleton, _ = computeMAT(image)
    assert not flux.any() and not skeleton.any()
    contours, ratings, branches = computeAllMATproperties(mat, image, "mirror")
    assert not branches
    assert list(contours) == list(ratings) == ["mirror"]
    assert not contours["mirror"].any()


def test_trace_junction_cycle_and_isolated_point():
    skeleton = np.zeros((13, 19), dtype=bool)
    skeleton[2, 1:8] = True
    skeleton[2:7, 4] = True
    skeleton[7:11, [11, 16]] = True
    skeleton[[7, 10], 11:17] = True
    skeleton[0, 18] = True
    radius = np.arange(skeleton.size).reshape(skeleton.shape)
    branches = traceSkeleton({"skeleton": skeleton, "distance_map": radius, "AOF": -radius})
    assert sorted(len(b["X"]) for b in branches) == [1, 4, 4, 5, 17]
    visits = np.zeros_like(radius)
    for branch in branches:
        coords = branch["X"], branch["Y"]
        np.add.at(visits, coords, 1)
        np.testing.assert_array_equal(branch["Radius"], radius[coords])
        np.testing.assert_array_equal(branch["AOF"], -radius[coords])
    np.testing.assert_array_equal(visits > 0, skeleton)
    assert visits[2, 4] == 3


def test_branch_properties_on_a_straight_uniform_axis():
    branch = {"X": np.full(13, 4), "Y": np.arange(13), "Radius": np.full(13, 4)}
    for prop in ["parallelism", "taper"]:
        scores = computeMATpropertyPerBranch(branch, prop)
        assert scores[6] == 1
        assert scores[0] == (1 / 2) ** 10
    np.testing.assert_allclose(computeMATpropertyPerBranch(branch, "separation"), 0.75 ** 10)
    np.testing.assert_allclose(computeMATpropertyPerBranch(branch, "mirror"), (12 / 13) ** 10)
    radius, dr, dx, dy = getBranchDerivative({"X": [1, 2, 3], "Y": [0, 0, 0], "R": [2, 4, 8]})
    np.testing.assert_array_equal([radius, dr, dx, dy], [[2, 3, 6], [1, 3, 3],
                                                         [1, 1, 1], [0, 0, 0]])


def test_branch_scores_match_reference_on_nonuniform_radii_and_bends():
    # MLV_toolbox computeMATpropertyPerBranch.m, K=5, GNU Octave 11.3.0.
    # Sample the endpoints, a fitted-section boundary and interior points.
    branch = {"X": np.arange(1, 16),
              "Y": [4, 5, 6, 6, 6, 6, 6, 5, 4, 3, 2, 2, 2, 2, 1],
              "Radius": [4, 4, 5, 6, 6, 6, 5, 5, 5, 4, 4, 3, 2, 3, 4]}
    expected = {
        "parallelism": [0.000286155956038379, 0.409200763977213, 0.371525365299025,
                        0.228853570132178, 0.000210166345004067],
        "separation": [0.0563135147094727, 0.151980048183311, 0.132780185226860,
                       0.0237949898338084, 0.0150175095456865],
        "mirror": [0.214058315601308, 0.242002826690493, 0.273188767409252,
                   0.307946147657439, 0.307946147657439],
    }
    for prop, reference in expected.items():
        scores = computeMATpropertyPerBranch(branch, prop, K=5)
        np.testing.assert_allclose(scores[[0, 5, 6, 11, 14]], reference, rtol=0, atol=1e-12)


def test_tangent_projection_uses_maximum_and_only_marks_contour_pixels():
    # Steeper radius changes than the axis step must still give real tangents.
    assert np.isfinite(getIntersectionTangents(1, 3, 2, 1, 4, 4)).all()
    image = np.ones((18, 21), dtype=bool)
    image[8, 4:17] = False
    ratings = np.zeros_like(image, dtype=float)
    ratings[4] = 0.8
    ratings[12] = 0.2
    branches = [{"X": np.full(13, row), "Y": np.arange(4, 17), "Radius": np.full(13, 4)}
                for row in (4, 12)]
    projected = mapMATtoContour(branches, image, ratings)
    np.testing.assert_allclose(projected, 0.8 * ~image)


def test_disconnected_segments_are_not_joined_and_missing_scores_are_nan():
    drawing = {"numContours": [[1]], "imsize": [[16, 9]],
               "contours": [[np.array([[1, 2, 4, 2], [10, 5, 12, 5]])]]}
    image = renderLinedrawing(drawing)
    assert np.sum(~image) == 7
    ratings = np.zeros(image.shape)
    ratings[5, 11] = 0.75
    result = MATpropertiesToContours(drawing, ratings, "mirror")
    assert np.isnan(result["mirror"][0]).sum() == 6
    assert result["mirrorMeans"][0] == 0.75
    assert result["mirror_allX"].tolist() == [11]
    assert result["mirror_allY"].tolist() == [5]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_complete_vector_pipeline_preserves_batch_shape_and_counts(count):
    drawings, mats, skeletons = computeAllMATfromVecLD([_drawing() for _ in range(count)])
    assert len(drawings) == len(mats) == len(skeletons) == count
    for drawing, mat, scores in zip(drawings, mats, skeletons):
        assert set(scores) == {"parallelism", "separation", "mirror"}
        for prop in scores:
            assert scores[prop].shape == mat["skeleton"].shape
            assert np.all(drawing[prop + "Means"] > 0)
            assert drawing[prop + "SumHistogram"].sum() == 84
            assert len(drawing[prop + "_allScores"]) == 84
