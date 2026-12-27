"""Compare Python geometry with a fresh MATLAB or Octave export.

From the pyMLV root, after running tests/export_geometry_reference.m:

    python tests/compare_geometry.py drawings.mat geometry_reference.mat
    python tests/compare_geometry.py drawings.mat geometry_reference.mat --baseline ../old-pyMLV

The optional baseline must be a trusted, unmodified checkout. The comparison
runs its computeContourProperties on the same input without cached features.
"""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLVcode.applyCircularAperture import applyCircularAperture
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.computeLength import _contours
from MLVcode.mergeLineSegments import mergeLineSegments
from MLVcode.rotateLinedrawing import rotateLinedrawing
from MLVcode.segmentContoursAtJunctions import segmentContoursAtJunctions
from MLVcode.splitLDmiddleSegmentsVsJunctions import splitLDmiddleSegmentsVsJunctions


def baseline_function(root):
    """Import the old module with its own absolute MLVcode dependencies."""
    root = root.resolve()
    if not (root / "MLVcode" / "computeContourProperties.py").is_file():
        raise FileNotFoundError(f"No MLVcode/computeContourProperties.py under {root}")

    def mlv_modules():
        return [k for k in sys.modules if k == "MLVcode" or k.startswith("MLVcode.")]

    current = {k: sys.modules.pop(k) for k in mlv_modules()}
    sys.path.insert(0, str(root))
    try:
        module = import_module("MLVcode.computeContourProperties")
        return module.computeContourProperties
    finally:
        sys.path.pop(0)
        for k in mlv_modules():
            del sys.modules[k]
        sys.modules.update(current)


def flatten(items):
    return np.concatenate([np.atleast_1d(x).ravel() for x in items]) if len(items) else np.array([])


def measurements(d):
    j = d["junctions"]
    fields = {
        "segmentCounts": list(map(len, d["lengths"][0])),
        "lengths": flatten(d["lengths"][0]),
        "contourLengths": d["contourLengths"],
        "orientations": flatten(d["orientations"]),
        "curvatures": flatten(d["curvatures"]),
        "positions": [x["position"] for x in j],
        "pairCounts": [len(x["contourIDs"]) for x in j],
        "contourIDs": flatten([x["contourIDs"] for x in j]) + 1,
        "segmentIDs": flatten([x["segmentIDs"] for x in j]) + 1,
        "rayCounts": [len(x["angles"]) for x in j],
        "angles": flatten([x["angles"] for x in j]),
        "minAngle": [x["minAngle"] for x in j],
        "maxAngle": [x["maxAngle"] for x in j],
        "types": [ord(ch) for x in j for ch in x["type"]],
    }
    middle, ends = splitLDmiddleSegmentsVsJunctions(d)
    for label, pieces in (("segmented", segmentContoursAtJunctions(d)),
                          ("middle", middle), ("ends", ends),
                          ("rotated", rotateLinedrawing(d, 31.125)),
                          ("clipped", applyCircularAperture(d)),
                          ("merged", mergeLineSegments(d, 1))):
        lines = _contours(pieces)
        fields[label + "Sizes"] = list(map(len, lines))
        fields[label + "Lines"] = flatten(lines)
    return fields


def compare_reference(fields, ref, drawing, maxima, strict=False):
    for key, values in fields.items():
        actual = np.asarray(values, dtype=float).ravel()
        expected = np.asarray(ref[key], dtype=float).ravel()
        context = f"drawing {drawing}, {key}"
        if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
            raise AssertionError(f"Nonfinite values in {context}")
        if actual.shape != expected.shape:
            raise AssertionError(f"{context}: {actual.shape} vs {expected.shape}")
        # A near-coincident vertex can yield a curvature over 1e13 deg/px.
        # Always report failures of the original absolute threshold. Only
        # accept them on tiny segments if BOTH the relative error and the
        # implied difference in turn angle are at roundoff scale.
        if key == "curvatures" and not strict:
            delta = np.abs(actual - expected)
            for k in np.flatnonzero(delta > 1e-8):
                length = fields["lengths"][k]
                relative = delta[k] / abs(expected[k]) if expected[k] else np.inf
                turn = delta[k] * length
                print(f"{context}, segment {k+1}: length {length:.5g}, absolute error "
                      f"{delta[k]:.8g}, relative {relative:.5g}, turn {turn:.5g} degrees")
                if not (0 < length < 1e-10 and relative <= 64 * np.finfo(float).eps
                        and turn < 1e-10):
                    raise AssertionError(f"{context}: excessive curvature error")
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, err_msg=context)
        error = np.max(np.abs(actual - expected), initial=0.0)
        maxima[key] = max(maxima.get(key, 0.0), float(error))


def baseline_changes(before, after):
    """Count changes independently of the junction enumeration order."""
    changes = Counter()
    for key in ("lengths", "orientations", "curvatures"):
        a, b = before[key], after[key]
        if key == "lengths":
            a, b = a[0], b[0]
        changes[key] = int(np.count_nonzero(np.abs(flatten(a) - flatten(b)) > 1e-9))

    old, new = before["junctions"], after["junctions"]
    a = np.array([x["position"] for x in old]).reshape(-1, 2)
    b = np.array([x["position"] for x in new]).reshape(-1, 2)
    close = cdist(a, b) < 1e-8
    if np.any(close.sum(axis=0) > 1) or np.any(close.sum(axis=1) > 1):
        raise AssertionError("Ambiguous junction position match")
    pairs = np.argwhere(close)
    changes["matched"] = len(pairs)
    changes["removed"] = len(old) - len(pairs)
    changes["added"] = len(new) - len(pairs)

    def membership(j):
        return sorted(zip(j["contourIDs"], j["segmentIDs"]))

    for i, k in pairs:
        x, y = old[i], new[k]
        changes["minAngle"] += int(abs(x["minAngle"] - y["minAngle"]) > 1e-9)
        changes["type"] += int(x["type"] != y["type"])
        changes["membership"] += int(membership(x) != membership(y))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="MAT file containing a vecLD struct array")
    parser.add_argument("reference", type=Path, help="Output of export_geometry_reference")
    parser.add_argument("--baseline", type=Path, help="Root of trusted original Python checkout")
    parser.add_argument("--strict", action="store_true",
                        help="Require absolute error <= 1e-8 even for near-singular curvature")
    args = parser.parse_args()

    # Preserve the row-cell input layout and default SciPy integer storage
    # types expected by the original Python notebook.
    samples = loadmat(args.data, variable_names=["vecLD"])["vecLD"].ravel(order="F")
    exported = loadmat(args.reference, mat_dtype=True)
    refs = exported["reference"].ravel(order="F")
    if len(samples) != len(refs) or not len(samples):
        raise ValueError("Expected equal, nonzero drawing counts")
    baseline = baseline_function(args.baseline) if args.baseline else None
    maxima = {}
    totals, changes, affected = Counter(), Counter(), Counter()
    for i, (sample, ref) in enumerate(zip(samples, refs), 1):
        # Explicitly omit all previously stored measurements.
        raw = {key: sample[key] for key in ("numContours", "contours", "imsize")}
        d = computeContourProperties(dict(raw))
        fields = measurements(d)
        compare_reference(fields, ref, i, maxima, args.strict)
        totals.update(contours=len(fields["segmentCounts"]), segments=len(fields["lengths"]),
                      junctions=len(d["junctions"]), cuts=len(fields["segmentedSizes"]),
                      middle=len(fields["middleSizes"]), ends=len(fields["endsSizes"]),
                      mergedSegments=sum(fields["mergedSizes"]))
        if baseline:
            delta = baseline_changes(baseline(dict(raw)), d)
            changes.update(delta)
            affected.update(k for k, count in delta.items() if count)
            if delta["added"] or delta["removed"]:
                print(f"Drawing {i}: added {delta['added']}, removed {delta['removed']}")

    engine = exported["engine"].item()
    policy = "strict" if args.strict else "with relative and turn checks for near-zero segments"
    print(f"Matched {len(refs)} drawings against {engine} (absolute tolerance 1e-8, {policy})")
    print("Totals", dict(totals))
    print("Maximum absolute errors", maxima)
    if baseline:
        print("Python baseline counts (numeric threshold 1e-9)", dict(changes))
        print("Drawings with nonzero counts", dict(affected))


if __name__ == "__main__":
    main()
