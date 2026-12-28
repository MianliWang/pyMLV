"""Exercise public entry points, including mode propagation through a batch."""
import numpy as np
import pytest

from MLVcode.computeAllMATfromVecLD import computeAllMATfromVecLD
from MLVcode.computeMAT import computeMAT
from MLVcode.extract2DSkeletonFromBinaryImage import extract2DSkeletonFromBinaryImage
from MLVcode.renderLinedrawing import renderLinedrawing


def drawing():
    return {"imsize": [48, 25], "numContours": 2,
            "contours": [[4, 7, 45, 7], [4, 19, 45, 19]]}


def test_parallel_lines_and_batch():
    mask = renderLinedrawing(drawing(), mode="portable")
    rgb = np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255
    mat, flux, skeleton, distance = computeMAT(rgb, mode="portable")
    assert skeleton[12, 8:40].all() and np.all(distance[12, 8:40] == 6)
    assert distance.dtype == np.float32 and np.isfinite(flux).all()
    assert not np.array_equal(mask, renderLinedrawing(drawing()))
    _, batch, _ = computeAllMATfromVecLD([drawing(), drawing()], mode="portable")
    for output in batch:
        for key in mat:
            np.testing.assert_array_equal(output[key], mat[key])


def test_solid_component_and_no_targets():
    _, _, _, boundary = extract2DSkeletonFromBinaryImage(np.zeros((2, 2)), 0.3, mode="portable")
    np.testing.assert_array_equal(~boundary, np.eye(2))
    _, flux, skeleton, distance = computeMAT(np.ones((13, 19)), mode="portable")
    assert not skeleton.any() and not flux.any() and np.isposinf(distance).all()
    with pytest.raises(ValueError, match="mode"):
        computeMAT(np.eye(7), mode="unknown")
