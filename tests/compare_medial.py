"""Compare flux and branch formulas using export_medial_reference.m inputs."""

from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLVcode.computeAOF import computeAOF
from MLVcode.computeMATpropertyPerBranch import computeMATpropertyPerBranch


def compare(path):
    ref = loadmat(path, mat_dtype=True)
    print("Shared medial-axis inputs from", ref["engine"].item())
    distance = ref["D"]
    # MATLAB uses one-based column-major indexing. Preserve its tie choices.
    coords = np.unravel_index(ref["IDX"].astype(int) - 1, distance.shape, order="F")
    indices = np.ravel_multi_index(coords, distance.shape)
    branch = {key: ref[key].ravel() for key in ("X", "Y", "Radius")}
    actual = {f"flux{r}": computeAOF(distance, indices, ref["normals"], r) for r in (1, 2)}
    for key in ("parallelism", "separation", "mirror"):
        actual[key] = computeMATpropertyPerBranch(branch, key)
    for key, values in actual.items():
        expected = ref[key].squeeze()
        assert np.isfinite(values).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(values, expected, atol=1e-10, rtol=0, err_msg=key)
        print(f"{key} maximum absolute error {np.abs(values - expected).max():.12g}")


if __name__ == "__main__":
    compare(sys.argv[1])
