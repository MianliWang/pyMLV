"""Compare Python statistics with a fresh MATLAB or Octave export.

From the pyMLV root, after running tests/export_stats_reference.m:

    python tests/compare_stats.py drawings.mat stats_reference.mat
"""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from MLVcode.averageProperty import averageProperty
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.getContourPropertiesStats import getContourPropertiesStats
from MLVcode.load_mat import load_drawings


STATS = ["orientation", "horver", "length", "curvature", "junctions"]
AVERAGES = ["orientation", "length", "curvature", "junctions"]
FIELDS = [
    "sumOrientationHistogram", "sumHorVerHistogram", "sumLengthHistogram",
    "sumCurvatureHistogram", "junctionTypeHistogram", "junctionAngleHistogram",
    "orientationHistograms", "normOrientationHistograms", "HorVerHistograms",
    "curvatureHistograms", "normCurvatureHistograms", "lengthHistograms",
    "normLengthHistograms", "junctionContourHistograms", "normJunctionContourHistograms",
    "normSumCurvatureHistogram", "normSumLengthHistogram", "normSumOrientationHistogram",
    "normJunctionTypeHistogram", "normJunctionAngleHistogram", "lengthBins",
    "curvatureBins", "orientationBins", "HorVerBins", "junctionAngleBins",
] + ["avg_" + name for name in AVERAGES]


def compare(source, reference, tolerance=1e-8):
    drawings = load_drawings(source)
    exported = loadmat(reference, variable_names=["reference", "engine"])
    if "engine" in exported:
        print("Reference engine", exported["engine"].item())
    expected = exported["reference"].ravel(order="F")
    if not drawings or len(drawings) != len(expected):
        raise ValueError(f"Input has {len(drawings)} drawings, reference has {len(expected)}")

    maxima = dict.fromkeys(FIELDS, 0.0)
    mismatches = []
    for number, (drawing, target) in enumerate(zip(drawings, expected), 1):
        computeContourProperties(drawing)
        getContourPropertiesStats(drawing, whichStats=STATS)
        for name in AVERAGES:
            drawing["avg_" + name] = averageProperty(drawing, name)
        for field in FIELDS:
            actual = np.atleast_2d(drawing[field]).astype(float)
            ref = np.asarray(target[field], dtype=float)
            if actual.shape != ref.shape:
                raise ValueError(f"Drawing {number} {field}: {actual.shape} vs {ref.shape}")
            # A mean on an empty drawing may be undefined on both sides.
            if field.startswith("avg_") and np.isnan(actual).all() and np.isnan(ref).all():
                continue
            diff = np.max(np.abs(actual - ref), initial=0.0)
            if not np.isfinite(diff) or diff > tolerance:
                mismatches.append((number, field, diff))
            maxima[field] = max(maxima[field], diff)

    print(f"Compared {len(drawings)} drawings, {len(FIELDS)} fields, absolute tolerance {tolerance:g}")
    for field, diff in maxima.items():
        print(f"{field}: {diff:.12g}")
    if mismatches:
        for number, field, diff in mismatches[:10]:
            print(f"Drawing {number} {field}: {diff:.12g}")
        raise AssertionError(f"{len(mismatches)} drawing/field comparisons failed")
    print(f"All comparisons passed. Maximum absolute error {max(maxima.values()):.12g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MAT file containing vecLD")
    parser.add_argument("reference", type=Path, help="Output from export_stats_reference.m")
    args = parser.parse_args()
    compare(args.input, args.reference)
