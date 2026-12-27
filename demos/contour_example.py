"""Recompute one line drawing and save its junction map and orientation histogram.

From the repository root:
    python demos/contour_example.py --index 57 --output contour_example.png
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # This example also runs on a headless machine.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MLVcode.computeContourProperties import computeContourProperties
from MLVcode.drawJunctions import drawJunctions
from MLVcode.drawLinedrawing import drawLinedrawing
from MLVcode.getContourPropertiesStats import getContourPropertiesStats
from MLVcode.histogramToTable import histogramToTable
from MLVcode.load_mat import load_drawings


DEFAULT_DATA = ROOT / "dataSets" / "Snodgrass_Vanderwart" / "Snodgrass_Vanderwart.mat"
COLORS = {"T": "#007f73", "Y": "#d7800d", "X": "#3160c5",
          "Arrow": "#bd405c", "Star": "#8542a5"}


def plot(drawing, counts, summary, index, output):
    ink = "#22344a"
    fig, (image, chart) = plt.subplots(1, 2, figsize=(11, 6), width_ratios=[1.25, 1])
    fig.subplots_adjust(left=0.045, right=0.94, top=0.77, bottom=0.14, wspace=0.23)
    fig.text(0.05, 0.90, f"Drawing {index}", fontsize=22, color=ink, weight="bold")
    fig.text(0.05, 0.84, summary, fontsize=11, color="#42576d")

    fig.text(0.27, 0.79, "Junctions by type", ha="center", color=ink, fontsize=12, weight="bold")
    drawLinedrawing(drawing, color=ink, lineWidth=1.1, ax=image)
    present = [kind for kind, count in counts.items() if count]
    if present:
        drawJunctions(drawing["junctions"], types=present, MarkerSize=5,
                      colors=[COLORS[k] for k in present], ax=image)
        image.get_legend().remove()
    image.set_title("")
    # Fit the drawing to the panel without changing its coordinates or aspect.
    if drawing["numContours"]:
        xy = np.concatenate(drawing["contours"]).reshape(-1, 2)
        if len(xy):
            low, high = xy.min(axis=0), xy.max(axis=0)
            pad = max(1, 0.05 * max(high - low))
            image.set(xlim=(low[0] - pad, high[0] + pad), ylim=(high[1] + pad, low[1] - pad))

    legend = [Line2D([], [], marker="o", color=COLORS[kind], linestyle="none",
                     label=f"{kind}  {count}") for kind, count in counts.items()]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.27, 0.12),
               ncol=len(legend), frameon=False, handlelength=0.6, columnspacing=1.2)

    # Opposite directions share a bin. Each segment contributes its length.
    lengths = drawing["sumOrientationHistogram"]
    shares = lengths * 100 / lengths.sum() if lengths.sum() else lengths
    labels = [f"{angle:g}\u00b0" for angle in drawing["orientationBins"]]
    bars = chart.barh(labels, shares, height=0.55, color="#236e89")
    chart.bar_label(bars, fmt="%.1f%%", padding=5, color=ink)
    chart.invert_yaxis()
    chart.set_xlim(0, max(1, shares.max() * 1.2))
    chart.set_xticks([])
    chart.tick_params(axis="y", length=0, pad=9, colors=ink)
    chart.spines[:].set_visible(False)
    chart.set_title("Share of line length by orientation", loc="center", color=ink, weight="bold", pad=8)
    chart.set_xlabel("22.5\u00b0 bins   \u00b7   0\u00b0 horizontal   \u00b7   90\u00b0 vertical", color="#42576d")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="MAT file containing vecLD")
    parser.add_argument("--index", type=int, default=57, help="One-based drawing number (default 57)")
    parser.add_argument("--output", type=Path, default=Path("contour_example.png"))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Cannot find {args.data}. Supply a MAT file with --data.")
    drawings = load_drawings(args.data)
    if not 1 <= args.index <= len(drawings):
        parser.error(f"--index must be between 1 and {len(drawings)}")

    # The loader discards cached MATLAB properties, including one-based junction IDs.
    drawing = computeContourProperties(drawings[args.index - 1])
    drawing, _, _, _ = getContourPropertiesStats(drawing)
    table = histogramToTable(drawing["junctionTypeHistogram"].astype(int), "juncType",
                             drawing["junctionTypeBins"])
    table.columns = drawing["junctionTypeBins"]
    segments = sum(len(lines) for lines in drawing["contours"])
    total = drawing["contourLengths"].sum()
    summary = (f'{drawing["numContours"]} contours   \u00b7   {segments} segments   \u00b7   '
               f'{total:,.2f} px of line   \u00b7   {len(drawing["junctions"])} junctions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(drawing, table.iloc[0].to_dict(), summary, args.index, args.output)
    print(f"Drawing {args.index} of {len(drawings)}")
    print(summary)
    print(table.to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
