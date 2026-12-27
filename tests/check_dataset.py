"""Check conservation and compare per-file counts to MATLAB R2025b.

From the repository root run python tests/check_dataset.py --workers 2.
By default, all 30 shared MAT files are required. Select individual files
by giving their paths after the command. See VALIDATION.md for provenance.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.getContourPropertiesStats import getContourPropertiesStats
from MLVcode.load_mat import load_drawings


def check_file(path):
    counts = np.zeros(4, dtype=np.int64)
    for i, d in enumerate(load_drawings(path), 1):
        computeContourProperties(d)
        _, h, _, _ = getContourPropertiesStats(
            d, whichStats=["orientation", "horver", "length", "curvature", "junctions"]
        )
        segments = sum(len(c) for c in d["contours"])
        total = d["contourLengths"].sum()
        junctions = d["junctions"]
        if not all(np.isfinite(c).all() for c in d["curvatures"]):
            raise ValueError(f"{path.name} drawing {i}: nonfinite curvature")
        if not all(np.isfinite(j["angles"]).all() for j in junctions):
            raise ValueError(f"{path.name} drawing {i}: nonfinite angle")
        if not np.isfinite(total) or not np.allclose(
                [np.sum(x) for x in h[:4]], total, atol=1e-8, rtol=1e-8):
            raise ValueError(f"{path.name} drawing {i}: lost line length")
        if len(h) != 6 or any(np.sum(x) != len(junctions) for x in h[4:]):
            raise ValueError(f"{path.name} drawing {i}: lost junctions")
        counts += [1, d["numContours"], segments, len(junctions)]
    return path.name, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with Path(__file__).with_name("matlab_counts.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        expected = {name: np.array(values, dtype=int) for name, *values in reader}
    files = args.files or sorted((ROOT / "dataSets").glob("*/*.mat"))
    if not args.files and sorted(p.name for p in files) != sorted(expected):
        raise ValueError("Expected the 30 MAT files listed in matlab_counts.csv")
    total = np.zeros(4, dtype=np.int64)
    different = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, counts in pool.map(check_file, files):
            total += counts
            delta = counts - expected[name]
            if np.any(delta):
                different.append(name)
            print(name, counts.tolist(), "delta vs MATLAB", delta.tolist(), flush=True)
    print("Totals (drawings, contours, segments, junctions)", total.tolist())
    if different:
        raise AssertionError(f"Counts differ in {different}")


if __name__ == "__main__":
    main()
