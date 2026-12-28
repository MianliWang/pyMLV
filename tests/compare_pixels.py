"""Compare freshly rendered drawings with export_pixel_reference.m outputs.

Run once per input file. Full-size rendering and 96-pixel medial-axis
measurements use the source vectors independently in each language.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLVcode.extract2DSkeletonFromBinaryImage import extract2DSkeletonFromBinaryImage
from MLVcode.load_mat import load_drawings
from MLVcode.renderLinedrawing import renderLinedrawing


def compare(data_file, out_dir, limit=None):
    drawings = load_drawings(data_file)
    if not drawings or (limit is not None and limit <= 0):
        raise ValueError("Expected at least one drawing")
    total = Counter()
    errors = Counter()
    maximum = 0.0
    mode = None
    for index, drawing in enumerate(drawings[:limit], 1):
        source = np.asarray(drawing["imsize"], dtype=float).ravel()
        target = np.maximum(1, np.floor(96 * source / max(source) + 0.5)).astype(int)
        full = renderLinedrawing(drawing, mode="portable")
        mask = renderLinedrawing(drawing, target, mode="portable")
        flux, skeleton, distance, thin = extract2DSkeletonFromBinaryImage(mask, 0.3, mode="portable")

        # Read only after computing all outputs. MATLAB dark offsets are
        # one-based in column-major order and need no coordinate matching.
        ref = loadmat(out_dir / f"{index:06d}.mat", mat_dtype=True)
        context = f"{data_file.name} drawing={index}"
        if mode is None:
            mode = ref["mode"].item()
        if (mode not in ("native", "portable") or mode != ref["mode"].item()
                or data_file.name != ref["file"].item() or index != ref["index"].item()
                or len(drawings) != ref["count"].item()
                or not np.array_equal(ref["source"].ravel(), source)
                or not np.array_equal(ref["target"].ravel(), target)
                or full.shape != tuple(source[::-1]) or mask.shape != tuple(target[::-1])):
            raise ValueError(f"Wrong reference or render dimensions for {context}")
        if full.dtype != bool or mask.dtype != bool:
            raise ValueError(f"Expected binary rendering for {context}")
        total.update(drawings=1, full=full.size, reduced=mask.size,
                     skeleton=int(np.count_nonzero(skeleton)))
        actual = np.flatnonzero(~full.ravel(order="F")) + 1
        expected = ref["dark"].ravel().astype(np.int64)
        if (expected.size and (expected[0] < 1 or expected[-1] > full.size
                               or np.any(np.diff(expected) <= 0))):
            raise ValueError(f"Invalid dark offsets for {context}")
        if not np.array_equal(actual, expected):
            delta = np.setxor1d(actual, expected, assume_unique=True)
            x, y = divmod(int(delta[0]) - 1, full.shape[0])
            errors["full"] += len(delta)
            print(f"MISMATCH {context} full pixels={len(delta)} first_xy=({x+1},{y+1})")

        for name, values in (("mask", mask), ("thin", thin), ("distance", distance),
                             ("flux", flux), ("skeleton", skeleton)):
            reference = ref[name]
            if values.shape != mask.shape or reference.shape != mask.shape:
                raise ValueError(f"Invalid {name} shape for {context}")
            if name == "flux":
                if not (np.isfinite(values).all() and np.isfinite(reference).all()):
                    raise ValueError(f"Nonfinite flux for {context}")
                diff = np.abs(values.astype(float) - reference.astype(float))
                maximum = max(maximum, float(diff.max()))
                mismatch = diff > 1e-9
            elif name == "distance":
                mismatch = values.astype(np.float32) != reference.astype(np.float32)
            else:
                mismatch = values != reference
            failed = int(np.count_nonzero(mismatch))
            if failed:
                row, col = np.argwhere(mismatch)[0]
                errors[name] += failed
                print(f"MISMATCH {context} {name} pixels={failed} first_xy=({col+1},{row+1}) "
                      f"python={values[row, col]} reference={reference[row, col]}")

    print(f"PIXELS {data_file.name} mode={mode} drawings={total['drawings']} "
          f"full={total['full']} reduced={total['reduced']} skeleton={total['skeleton']} "
          f"maxFluxError={maximum:.12g} mismatches={sum(errors.values())}", flush=True)
    if errors:
        raise AssertionError(f"{data_file.name} mismatched pixel counts {dict(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_file", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    compare(args.data_file, args.out_dir, args.limit)
