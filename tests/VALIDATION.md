# Recomputing angles and lengths in pyMLV

This fork compares [the original Python code](https://github.com/bwlabToronto/pyMLV/tree/14b3183b91146b1021eb7ef97db75ad703b06832) with [the tested revision](https://github.com/MianliWang/pyMLV/tree/a2024d72831bbc2e9d52d4ce5661dce8f8488110). The examples below use the original coordinates. Both implementations recompute measurements without consulting stored junctions. These checks test numerical behavior. They do not measure perceptual accuracy.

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

[Python CI](https://github.com/MianliWang/pyMLV/actions/runs/52160241897) ran 146 tests with warnings treated as errors, generated the example figure and executed both original notebooks on Python 3.12. The tests include analytic geometry, input shape and dtype, contour splitting, length conservation, histogram bins, table output, model prediction and rendering. The [file-level check](check_dataset.py) independently recomputed each drawing and compared [four totals per file](matlab_counts.csv) against a [native MATLAB run](https://github.com/MianliWang/MLV_toolbox/actions/runs/52157865527/job/161283615103) preceding the final angular tie rules. All 30 files matched. These totals alone cannot detect differences in label assignments.

A [separate per-drawing run](https://github.com/MianliWang/MLV_toolbox/actions/runs/52160821278/job/161293083890) used the final angular rules. MATLAB exported fresh statistics for all 30 files. Python recomputed the same 29 fields for each of the 3,017 drawings. Every comparison passed at absolute tolerance 10⁻⁸. The largest absolute difference was about 1.09 × 10⁻¹⁰. The [workflow](https://github.com/MianliWang/MLV_toolbox/blob/7c979fdc354cf2e38071ac01e3a877c127c81919/.github/workflows/all-statistics.yml) lists the exact inputs and commands. Detailed segment-by-segment geometry checks below cover the 260 objects.

| Dataset | Drawings | Contours | Segments | Junctions |
|---|---:|---:|---:|---:|
| Architecture | 200 | 84,456 | 177,607 | 51,756 |
| IAPS | 1,182 | 245,442 | 947,791 | 127,997 |
| OASIS | 900 | 198,765 | 501,728 | 119,175 |
| Snodgrass and Vanderwart | 260 | 6,567 | 71,864 | 5,917 |
| Toronto Scenes | 475 | 143,343 | 585,249 | 90,038 |
| Total | 3,017 | 678,573 | 2,284,239 | 394,883 |

[Cross-language CI](https://github.com/MianliWang/MLV_toolbox/actions/runs/52160264166/job/161291293872) paired pyMLV with [MATLAB R2025b Update 7](https://github.com/MianliWang/MLV_toolbox/tree/cc157d377ea667f8832d0e2826860757eaeeab69). The 260 drawings used the same MAT file in both checkouts (Git blob `8a68591a2ca865aa1b54283c31657789f1ff345d`). A local Windows R2025b Update 4 run supplied a second reference.

- **Geometry** covers 26 fields including junction positions, IDs, types, gaps, cuts, rotations, clipping and merging. Junction positions, memberships and labels agreed exactly. The maximum angular gap error was below 1.5 × 10⁻¹³° in both runs. The absolute tolerance is 10⁻⁸, with the curvature exception below.
- **Statistics** covers 29 fields, including per-contour arrays, global histograms, bin coordinates and averages. Maximum absolute difference was 1.10 × 10⁻¹¹ or less on the 260 objects. Undefined averages must agree as NaN. All other values use a fixed absolute tolerance of 10⁻⁸.
- **Medial axis** uses a shared 19 × 29 distance field, nearest-pixel indices and normals for two flux arrays. A separate branch tests parallelism, separation and mirror scores. Maximum absolute difference over these five arrays was below 1.5 × 10⁻¹⁴. Rasterization, nearest-pixel tie choices and skeleton thinning can differ. Python taper uses three-point smoothing. Full pixel-level agreement has not been demonstrated.

### Where a strict absolute comparison fails

Near-coincident vertices can produce very large curvature in degrees per pixel. In the Windows run, four segments exceeded the absolute threshold. Segment numbers here are flattened within each drawing, starting at one.

| Drawing | Segment | Length (px) | Absolute error (°/px) | Relative error |
|---:|---:|---:|---:|---:|
| 9 | 166 | 3.2155 × 10⁻¹³ | 0.087890625 | 6.03 × 10⁻¹⁵ |
| 27 | 145 | 1.1369 × 10⁻¹³ | 0.25 | 8.44 × 10⁻¹⁶ |
| 140 | 268 | 1.1369 × 10⁻¹³ | 0.0625 | 1.45 × 10⁻¹⁶ |
| 144 | 97 | 2.2737 × 10⁻¹³ | 0.125 | 1.83 × 10⁻¹⁵ |

On Linux the affected drawings were 9, 140 and 144. The 260 objects contain 19 positive segment lengths below 10⁻⁸ pixels. The comparator prints every discrepancy exceeding the absolute threshold. It permits one only for positive lengths below 10⁻¹⁰ pixels when relative error is at most 64 double-precision machine epsilons and the implied turn error (absolute difference times segment length) is below 10⁻¹⁰°. The measured curvature is preserved. Use `--strict` to disable the exception and reproduce the absolute-only failure. Treat individual curvature values on nearly coincident vertices with caution.

## Reproduce the runs

Start in this branch's repository root with a fresh Python 3.12 environment. The complete dataset check needs all 30 bundled MAT files. Follow the original licensing and dataset terms.

```sh
python -m pip install -r requirements-test.txt -c tests/constraints.txt
python -m pytest -q -W error
python demos/contour_example.py --index 57
python -W error tests/check_dataset.py --workers 3
```

For the cross-language check, place a checkout of [the tested MATLAB code](https://github.com/MianliWang/MLV_toolbox/tree/82bb59beac1c746b7b9c1498a3c59296a3c0b0b4) beside this repository under `MLV_toolbox`. Start a fresh MATLAB session in the **pyMLV** root with Image Processing Toolbox and Statistics and Machine Learning Toolbox available. Choose unused output filenames.

```matlab
addpath(fullfile(pwd,'..','MLV_toolbox','MLVcode'),fullfile(pwd,'tests'))
data = fullfile(pwd,'dataSets','Snodgrass_Vanderwart','Snodgrass_Vanderwart.mat');
export_geometry_reference(data,'geometry_reference.mat')
export_stats_reference(data,'stats_reference.mat')
export_medial_reference('medial_reference.mat')
```

Run these commands from the same directory.

```sh
python tests/compare_geometry.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat geometry_reference.mat
python tests/compare_stats.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat stats_reference.mat
python tests/compare_medial.py medial_reference.mat
```

The stricter diagnostic stops at the first excessive absolute difference, drawing 9 in the reported runs.

```sh
python tests/compare_geometry.py dataSets/Snodgrass_Vanderwart/Snodgrass_Vanderwart.mat geometry_reference.mat --strict
```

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
