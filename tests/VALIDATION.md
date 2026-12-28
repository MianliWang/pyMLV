# Recomputing angles and lengths in pyMLV

This fork compares [the original Python code](https://github.com/bwlabToronto/pyMLV/tree/14b3183b91146b1021eb7ef97db75ad703b06832) with [the tested revision](https://github.com/MianliWang/pyMLV/tree/7984e9a7a1ae935b54adfa468ba49497033e70be). The examples below use the original coordinates. Both implementations recompute measurements without consulting stored junctions. These checks test numerical behavior. They do not measure perceptual accuracy.

## A 512-pixel stem can disappear

Run this in the repository root with NumPy installed.

```python
import numpy as np
from MLVcode.computeJunctions import computeJunctions

bar = np.array([[10, 520, 70, 520]], dtype=np.uint16)
stem = np.array([[40, 8, 40, 520]], dtype=np.uint16)
d = {"numContours": np.array([[2]]), "contours": [[bar, stem]]}
out = computeJunctions(d)
print(out["contourLengths"], len(out["junctions"]))
```

The original returns lengths 60 and 0 with no junction. The revised code returns 60 and 512 with one right-angle T. Squaring 512 in unsigned 16-bit arithmetic wraps to zero. The fix converts the coordinates to floating point before subtracting and squaring.

This also occurs in the Snodgrass and Vanderwart file, drawing 57, contour 37 (one-based). Its endpoints are `[1260, 662, 1260, 1174]`. MATLAB loads this contour as double. SciPy 1.15.2 returns uint16 by default and float64 with `mat_dtype=True`. With default loading, the original Python pipeline finds 56 junctions. With float64 it finds 57. Both inputs now give 57, including the T at (1260, 1174). See the [regression test](test_geometry.py) and [standalone example](../demos/contour_example.py).

This input-type check was repeated on all 260 objects. For 562 of 6,567 contours in 57 drawings, the two loaders produced uint16 and float64 respectively. All 26 geometry fields were exactly equal between the two Python runs on Windows. To repeat this check from the repository root, run the following in Python.

```python
import sys
import numpy as np
from scipy.io import loadmat
sys.path.insert(0, "tests")
from compare_geometry import computeContourProperties, measurements

path = "dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat"
def read(flag):
    return loadmat(path, mat_dtype=flag)["vecLD"].ravel(order="F")

def measure(raw):
    d = {k: raw[k] for k in ("numContours", "contours", "imsize")}
    return measurements(computeContourProperties(d))

for a, b in zip(read(False), read(True), strict=True):
    x, y = measure(a), measure(b)
    for field in x:
        np.testing.assert_array_equal(x[field], y[field], err_msg=field)
```

## A right-angle T should survive rotation

For a bar from (1, 1) to (11, 11) and a stem from (6, 6) to (11, 1), the minimum angle is 90°. The original interior-ray calculation reverses the horizontal component relative to the endpoint convention. The measured minimum can become 0°. Rotating a perpendicular T from 0° to 180° in 1° steps produced 178 discrepancies above 10⁻⁷° on the original Python revision and zero on the revised one. The [MATLAB experiment](https://github.com/MianliWang/MLV_toolbox/blob/fix/contour-geometry-validation/tests/VALIDATION.md) isolates the two ray calculations on frozen positions and segment IDs.

[Frozen-geometry check](compare_frozen_angles.py). The test fixes the original MATLAB detector's positions and segment IDs and selects simple T shapes using distances alone. Both Python classifiers received the same coordinates and floating-point orientation convention. The acute reference angle uses the absolute determinant and absolute dot product of the two segment vectors with atan2. Across 3,283 eligible junctions in 236 drawings, 3,034 original Python angles differed by more than 10⁻⁷°. The revised code had zero discrepancies at that tolerance, with a maximum absolute error of 2.37 × 10⁻¹⁰° or less. These counts were reproduced from both MATLAB R2025b Update 4 and Octave snapshots. This comparison isolates the angle functions from detection and from the original Python orientation routine's integer conversion.

The [first cross-language comparison](https://github.com/MianliWang/MLV_toolbox/actions/runs/52158431284/job/161285430462) also exposed a histogram boundary. In a [second run](https://github.com/MianliWang/MLV_toolbox/actions/runs/52159443847/job/161288670498), drawing 27, junction 52 measured 90.000000000000227° and 90.000000000000242°. The earlier tie rule split these between adjacent bins. Both implementations now vote for the lower bin within 10⁻¹²° of a boundary and include ties at 160° and 200° in the T class. Measured angles remain unchanged. The tests also check values outside that tolerance.

## What changed on the 260 objects

For the Python comparison, [compare_geometry.py](compare_geometry.py) keeps the original SciPy row-cell layout and default storage types. It matches positions uniquely within 10⁻⁸ pixels. All 5,916 original positions matched. Drawing 57 gained one junction. The following differences concern recomputed values, with a threshold of 10⁻⁹ for numerical changes. Multiple repairs contribute to these counts.

| Field | Values changed | Drawings affected |
|---|---:|---:|
| Segment length | 4,565 | 57 |
| Orientation | 4,447 | 254 |
| Curvature | 9,783 | 258 |
| Minimum angle at matched positions | 4,419 | 241 |
| Junction label at matched positions | 37 | 30 |
| Participating contour and segment IDs at matched positions | 628 | 178 |

## Independent checks and comparisons

[Python 3.12 CI](https://github.com/MianliWang/pyMLV/actions/runs/52247237970) passed 183 tests with warnings treated as errors, executed both notebooks and checked the [per-file totals](matlab_counts.csv). [MATLAB R2025b Update 7](https://github.com/MianliWang/MLV_toolbox/actions/runs/52247263299/job/161570097094) independently recomputed the same counts. The [validation checkout](https://github.com/MianliWang/MLV_toolbox/tree/a2feda4b24c8091e7cb798194e7ddb6b39e3bbe1) and [MATLAB fix](https://github.com/MianliWang/MLV_toolbox/tree/d25f9d96f9210b09467cfd097d9836589aae00c5) use identical toolbox sources.

| Dataset | Drawings | Contours | Segments | Junctions |
|---|---:|---:|---:|---:|
| Architecture | 200 | 84,456 | 177,607 | 51,756 |
| IAPS | 1,182 | 245,442 | 947,791 | 127,997 |
| OASIS | 900 | 198,765 | 501,728 | 119,175 |
| Snodgrass and Vanderwart | 260 | 6,567 | 71,864 | 5,917 |
| Toronto Scenes | 475 | 143,343 | 585,249 | 90,038 |
| Total | 3,017 | 678,573 | 2,284,239 | 394,883 |

### Geometry and statistics

Both languages started from vector coordinates and discarded cached measurements. All 30 files passed both checks. Each numeric field uses an absolute tolerance of 10⁻⁸ with zero relative tolerance. Undefined averages must agree as NaN.

| Test | Coverage | Maximum absolute difference |
|---|---|---:|
| [Geometry](https://github.com/MianliWang/MLV_toolbox/actions/runs/52247263332) | 26 fields on 3,017 drawings | 1.82 × 10⁻¹² |
| Curvature alone | 2,284,239 segments | 1.28 × 10⁻¹³ |
| Junction positions, labels and memberships | 394,883 junctions | 0 |
| [Statistics](https://github.com/MianliWang/MLV_toolbox/actions/runs/52247263212) | 29 fields on 3,017 drawings | 1.10 × 10⁻¹⁰ or less |

Earlier Windows comparisons failed the absolute curvature test in drawings 9, 27, 140 and 144. The 260 objects include 19 positive lengths below 10⁻⁸ pixels. Both versions retain these steps. Below 2⁻¹⁶ pixels they evaluate the turn from scaled dot and determinant terms in a fixed operation order. This avoids subtracting rounded orientations before dividing by a very small length. The [comparator](compare_geometry.py) now applies the same absolute test to every segment, including those 19. The old `--strict` flag is accepted for compatibility. Extremely large curvature at tiny steps still warrants caution in analysis.

The [first expanded run](https://github.com/MianliWang/MLV_toolbox/actions/runs/52246030169) exposed three issues outside the object subset. Circular clipping now distinguishes an actual join from a path that leaves the disk and retraces its steps. In deduplication, a rejected contour can no longer eliminate the last representative of a group. Both versions prioritize greater length, then the later index, and split paths at pen lifts. MATLAB now retains a loop that ends at a previously visited junction. [Regression tests](test_aperture_parity.py) cover tangency, outward contacts and subpixel chords.

### Rendering and medial axes

Python's **optional** `mode="portable"` uses one-based input coordinates, one-pixel strokes and eight directional thinning passes. Use it for both rendering and extraction. Defaults remain Pillow with zero-based coordinates and Zhang–Suen thinning. Python array indices remain zero-based in both modes.

```python
from MLVcode.load_mat import load_drawings
from MLVcode.renderLinedrawing import renderLinedrawing
from MLVcode.computeMAT import computeMAT

d = load_drawings("dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat")[56]
image = renderLinedrawing(d, mode="portable")
mat, flux, skeleton, distance = computeMAT(image, mode="portable")
print(image.shape, skeleton.sum())  # (1576, 2248) 11482
```

The [pixel comparison](https://github.com/MianliWang/MLV_toolbox/actions/runs/52247263310) used the native MATLAB renderer (`insertShape`, black on white, no smoothing), `bwmorph`, `bwdist` and area opening. [MATLAB](export_pixel_reference.m) and [Python](compare_pixels.py) rendered from the same source vectors independently. The exporter batches opaque strokes and checks the unbatched result on the first drawing of every file at each size. Original-size black pixel indices encode the entire binary mask. No image registration or spatial tolerance was used.

| Output | Drawings | Pixels per field | Result |
|---|---:|---:|---|
| Original-size rendering | 3,017 | 1,992,949,510 | Exact |
| Rendering, thinned boundary, single-precision distance and skeleton at 96 px on the long side | 3,017 | 21,151,872 | Exact |
| Summed outward flux at that same scale | 3,017 | 21,151,872 | Maximum absolute error 2.85 × 10⁻¹⁴ or less |

The reduced masks contain 1,828,798 skeleton pixels. The default extraction uses a flux threshold of 0.3 over 60 samples. The flux tolerance is 10⁻⁹. See [results per file](pixel_results.csv). MATLAB also checked its own toolbox-independent mode against native functions on the first three reduced drawings per file. The [original-size check](https://github.com/MianliWang/MLV_toolbox/actions/runs/52246498099) compared both MATLAB modes and Python on **five** examples only, one per dataset. All five skeletons and distance maps matched exactly. This earlier check used the same rasterization and extraction sources. It used drawing 57 of Snodgrass and Vanderwart, drawing 11 of mountains, and drawing 1 in high ceiling and the first IAPS and OASIS files.

On Windows, MATLAB R2025b Update 4 in portable mode independently reproduced the 260 objects at both rendering scales and the reduced medial axes, plus the full-size transform for object 57. As a control, [compare_modes.py](compare_modes.py) on the 260 reduced drawings found 88,687 raster and 46,325 skeleton pixels differing between Python defaults and portable mode. Holding the portable raster fixed left 17,423 differing skeleton pixels. These differences depend on coordinate and thinning conventions.

A [separate formula check](https://github.com/MianliWang/MLV_toolbox/actions/runs/52247263394) reused a 19 × 29 distance field and boundary indices for two flux arrays, plus a branch for parallelism, separation and mirror scores. Maximum absolute error across the five arrays was below 2.2 × 10⁻¹⁴. Branch tracing, taper smoothing and downstream score maps have no general pixel-equivalence claim. The comparison does not establish accuracy against human labels or results for untested line widths and antialiasing.

## Reproduce the runs

Start in this branch's repository root with a fresh Python 3.12 environment. The complete dataset check needs all 30 bundled MAT files. Follow the original licensing and dataset terms.

```sh
python -m pip install -r requirements-test.txt -c tests/constraints.txt
python -m pytest -q -W error
python demos/contour_example.py --index 57
python -W error tests/check_dataset.py --workers 3
```

For the cross-language check, place a checkout of [the tested MATLAB code](https://github.com/MianliWang/MLV_toolbox/tree/d25f9d96f9210b09467cfd097d9836589aae00c5) beside this repository under `MLV_toolbox`. Start a fresh MATLAB session in the **pyMLV** root with Image Processing Toolbox, Computer Vision Toolbox and Statistics and Machine Learning Toolbox available. Choose unused output filenames.

```matlab
addpath(fullfile(pwd,'..','MLV_toolbox','MLVcode'),fullfile(pwd,'tests'))
data = fullfile(pwd,'dataSets','Snodgrass_Vanderwart','Snodgrass_Vanderwart.mat');
export_geometry_reference(data,'geometry_reference.mat')
export_stats_reference(data,'stats_reference.mat')
export_medial_reference('medial_reference.mat')
export_pixel_reference(data,'reference_pixels','native')
```

Run these commands from the same directory.

```sh
python tests/compare_geometry.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat geometry_reference.mat
python tests/compare_stats.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat stats_reference.mat
python tests/compare_medial.py medial_reference.mat
python tests/compare_pixels.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat reference_pixels
python tests/compare_modes.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat
```

For base MATLAB, change the last export's mode to `'portable'` in a fresh directory. The last two Python commands then compare the portable implementations and quantify the effect of the default Python conventions. The five-array `export_medial_reference` check still needs the original toolboxes. Each pixel export creates one MAT file per drawing. Use a separate directory per input file.

To reproduce the before/after counts, make a separate worktree of the trusted original Python revision. The optional baseline flag imports and runs that code.

```sh
git worktree add --detach ../old-pyMLV 14b3183b91146b1021eb7ef97db75ad703b06832
python tests/compare_geometry.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat geometry_reference.mat --baseline ../old-pyMLV
```

For the separate frozen-geometry comparison, first run the parent snapshot block in the [MATLAB instructions](https://github.com/MianliWang/MLV_toolbox/blob/fix/contour-geometry-validation/tests/VALIDATION.md#reproduce-the-checks). Use its output directory and the same original Python worktree. The script loads only the old angle classifier from that checkout.

```sh
python tests/compare_frozen_angles.py ../mlv-baseline --baseline ../old-pyMLV
```

The MATLAB reference shares design choices with this port. Agreement across implementations complements tests against independent geometric calculations. It cannot establish human judgments, model performance on new stimuli or the effect on any published study.
