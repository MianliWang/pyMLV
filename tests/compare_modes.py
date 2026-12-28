"""Compare the two pyMLV conventions on the same one-based source data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MLVcode.computeMAT import computeMAT
from MLVcode.load_mat import load_drawings
from MLVcode.renderLinedrawing import renderLinedrawing


def compare(data):
    counts = np.zeros((3, 2), dtype=int)
    total = 0
    drawings = load_drawings(data)
    for d in drawings:
        source = np.asarray(d["imsize"], dtype=float).ravel()
        target = np.maximum(1, np.floor(96 * source / max(source) + 0.5)).astype(int)
        image = renderLinedrawing(d, target, mode="portable")
        default = renderLinedrawing(d, target)
        skeleton = computeMAT(image, mode="portable")[2]
        for i, (a, b) in enumerate(((default, image), (computeMAT(default)[2], skeleton),
                                    (computeMAT(image)[2], skeleton))):
            n = np.count_nonzero(a != b)
            counts[i] += (n > 0, n)
        total += image.size
    print(f"{len(drawings)} drawings, {total} pixels")
    for name, (drawings, pixels) in zip(("raster", "skeleton", "skeleton with identical raster"), counts):
        print(f"{name} differs on {drawings} drawings, {pixels} pixels")


if __name__ == "__main__":
    compare(sys.argv[1])
