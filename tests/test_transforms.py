"""Projection, rigid transforms and MAT-cell loading across supported layouts."""
import importlib
import pkgutil

import numpy as np
import pytest
from scipy.io import savemat

import MLVcode
from MLVcode.applyCircularAperture import applyCircularAperture as clip
from MLVcode.computeLength import _contours, computeLength
from MLVcode.load_mat import load_drawings, load_mat
from MLVcode.randomlyShiftContours import randomlyShiftContours as shift
from MLVcode.rotateLinedrawing import rotateLinedrawing as rotate


def drawing(*lines):
    return dict(imsize=[20, 10], numContours=len(lines), contours=list(lines),
                originalImage="test", lineMethod="synthetic")


def test_module_imports():
    for item in pkgutil.iter_modules(MLVcode.__path__):
        importlib.import_module("MLVcode." + item.name)


def test_crossing_chord_both_ends_outside():
    d = drawing([[1, 5, 19, 5], [19, 5, 19, 8], [19, 8, 1, 8]])
    a, b = _contours(clip(d))
    np.testing.assert_allclose(a, [[5, 5, 15, 5]])
    np.testing.assert_allclose(b, [[14, 8, 6, 8]])


def test_clip_entry_stays_connected_and_ignores_tangencies():
    d = drawing([[1, 5, 8, 5], [8, 5, 8, 5], [8, 5, 19, 5]], [[1, 9, 19, 9]])
    [line] = _contours(clip(d, 4))
    np.testing.assert_allclose(line, [[6, 5, 8, 5], [8, 5, 14, 5]])
    assert clip(d, 0)["numContours"] == 0


@pytest.mark.parametrize("angle", [0, 90, -180, 270, 360, 31.1234, -412.75])
def test_rotation_is_rigid_and_reversible(angle):
    d = computeLength(drawing(np.array([[8, 6, 12, 7], [12, 7, 19, 1]], np.uint16)))
    copy = d["contours"][0].copy()
    out = rotate(d, angle)
    assert "lengths" not in out
    np.testing.assert_allclose(computeLength(out)["contourLengths"], d["contourLengths"],
                               atol=1e-13, rtol=0)
    np.testing.assert_allclose(_contours(rotate(out, -angle))[0], copy, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(d["contours"][0], copy)
    if angle == 90:
        np.testing.assert_array_equal(out["contours"][0][0], [9, 3, 8, 7])


@pytest.mark.parametrize("limit", [0, 3, (0, 1), [2.8, 4], None])
def test_seeded_integer_translation_within_image(limit):
    d = drawing([[1, 3, 20, 5]], [[12, 9, 7, 5], [7, 5, 10, 2]])
    bound = np.array(d["imsize"] if limit is None else limit)
    rng = np.random.default_rng(12)
    for _ in range(50):
        for old, new in zip(_contours(d), _contours(shift(d, limit, rng=rng)), strict=True):
            diff = (new - old).reshape(-1, 2)
            assert (diff == diff[0]).all() and (np.abs(diff) <= bound).all()
            assert (np.floor(diff) == diff).all()
            assert np.all(new >= 1) and np.all(new.reshape(-1, 2) <= d["imsize"])


def test_translation_includes_both_limits():
    rng = np.random.default_rng(92)
    d = drawing([[2, 1, 19, 10]])
    assert {shift(d, 1, rng=rng)["contours"][0][0, 0] for _ in range(40)} == {1, 2, 3}
    with pytest.raises(ValueError, match="No allowed"):
        shift(drawing([[1, 1, 21, 10]]), 20)


@pytest.mark.parametrize("operation", [clip, rotate, shift])
def test_bad_parameters_and_empty_drawings(operation):
    d = drawing()
    assert _contours(operation(d, 0)) == []
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError):
            operation(d, value)
    if operation != rotate:
        with pytest.raises(ValueError):
            operation(d, -1)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_read_and_transform_matlab_row_cells(tmp_path, count):
    cells = np.empty((1, count), dtype=object)
    for i in range(count):
        cells[0, i] = np.array([[5, 4 + i, 15, 4 + i]], dtype=np.uint16)
    path = tmp_path / "test.mat"
    savemat(path, {"vecLD": dict(numContours=count, imsize=[20, 10], contours=cells,
                                  junctions="stale")})
    [fresh] = load_drawings(path)
    raw = load_mat(path)["vecLD"][0, 0]
    assert "junctions" not in fresh and "junctions" in raw.dtype.names
    for op, arg in [(clip, 3), (rotate, 27), (shift, 0)]:
        a, b = op(raw, arg), op(fresh, arg)
        assert a["contours"].shape == (1, count)
        assert b["numContours"] == count
        for left, right in zip(_contours(a), _contours(b), strict=True):
            np.testing.assert_allclose(left, right)


def test_loader_rejects_missing_struct(tmp_path):
    path = tmp_path / "not_a_drawing.mat"
    savemat(path, {"image": np.ones((2, 3))})
    with pytest.raises(ValueError, match="vecLD"):
        load_drawings(path)
