"""Rescore frozen MATLAB detections with two Python angle classifiers.

Use the original MATLAB snapshots from capture_mlv_reference.m. The
--baseline directory must be a trusted checkout of the original pyMLV.
"""

import argparse
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLVcode.computeJunctionAnglesTypes import computeJunctionAnglesTypes
from MLVcode.computeOrientation import computeOrientation


def reference_angle(p, a, b):
    """Select a simple T by coordinates alone and measure its acute gap."""
    u, v = a[2:] - a[:2], b[2:] - b[:2]
    if min(np.linalg.norm(u), np.linalg.norm(v)) <= 4:
        return None
    for stem, bar in ((a, b), (b, a)):
        if min(np.linalg.norm(p - stem[:2]), np.linalg.norm(p - stem[2:])) >= 1e-8:
            continue
        direction = bar[2:] - bar[:2]
        length = np.linalg.norm(direction)
        unit = direction / length
        offset = p - bar[:2]
        along = np.dot(offset, unit)
        if 2 < along < length - 2 and np.linalg.norm(offset - along * unit) <= 1e-8:
            determinant = u[0] * v[1] - u[1] * v[0]
            return np.degrees(np.arctan2(abs(determinant), abs(np.dot(u, v))))
    return None


def score(snapshot, original):
    d = loadmat(snapshot, variable_names=["d"], mat_dtype=True)["d"][0, 0]
    # Keep the row-cell representation for the old function. Do not let
    # its upstream int32 rounding affect this comparison of ray directions.
    drawing = computeOrientation({k: d[k] for k in ("numContours", "contours")})
    selected, expected = [], []
    for raw in d["junctions"].ravel(order="F"):
        cs = raw["contourIDs"].ravel().astype(int) - 1
        ss = raw["segmentIDs"].ravel().astype(int) - 1
        if len(cs) != 2:
            continue
        p = raw["position"].ravel()
        a, b = (drawing["contours"][0, c][s] for c, s in zip(cs, ss, strict=True))
        angle = reference_angle(p, a, b)
        if angle is not None:
            selected.append(dict(position=p, contourIDs=cs.tolist(), segmentIDs=ss.tolist()))
            expected.append(angle)

    def measure(classifier):
        out = classifier([j.copy() for j in selected], drawing)
        if len(out) != len(expected):
            raise AssertionError(f"{snapshot.name} changed the number of selected junctions")
        observed = np.array([j["minAngle"] for j in out])
        if not np.isfinite(observed).all():
            raise AssertionError(f"{snapshot.name} contains a nonfinite angle")
        return np.abs(observed - expected)

    return measure(original), measure(computeJunctionAnglesTypes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    source = args.baseline / "MLVcode" / "computeJunctionAnglesTypes.py"
    original = runpy.run_path(str(source))["computeJunctionAnglesTypes"]
    files = [args.snapshots / f"ref{i:03d}.mat" for i in range(1, 261)]
    pairs = [score(path, original) for path in files]
    before, after = map(np.concatenate, zip(*pairs))
    eligible = sum(bool(len(a)) for a, b in pairs)
    print(f"{len(after)} frozen T geometries across {eligible} drawings")
    for name, error in (("Original", before), ("Revised", after)):
        print(name, "outside 1e-7 degrees", np.count_nonzero(error > 1e-7),
              "max absolute error", error.max(initial=0.0))
    if (len(after), eligible) != (3283, 236) or np.any(after > 1e-7):
        raise AssertionError("Check the source snapshots and revised angles")


if __name__ == "__main__":
    main()
