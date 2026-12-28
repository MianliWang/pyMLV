import numpy as np
from scipy import ndimage

from MLVcode.computeGradientVectorField import computeGradientVectorField
from MLVcode.sample_sphere_2D import sample_sphere_2D
from MLVcode.computeAOF import computeAOF
from MLVcode._thinning import thin as _portable_thin


# Zhang-Suen thinning with the eight neighbors numbered clockwise from north.
# Encode each neighborhood once per pass and look up both deletion rules.
_NEIGHBORS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]])


def _deletion_rules():
    bits = (np.arange(256)[:, None] & (1 << np.arange(8))) != 0
    count = bits.sum(axis=1)
    transitions = (~bits & np.roll(bits, -1, axis=1)).sum(axis=1)
    eligible = (count >= 2) & (count <= 6) & (transitions == 1)
    north, east, south, west = bits[:, ::2].T
    return (eligible & ~(north & east & south) & ~(east & south & west),
            eligible & ~(north & east & west) & ~(north & south & west))


_DELETE = _deletion_rules()


def _thin(mask):
    result = np.array(mask, dtype=bool, copy=True)
    while True:
        changed = False
        for rule in _DELETE:
            codes = ndimage.correlate(result, _NEIGHBORS, output=np.uint8, mode="constant")
            remove = result & rule[codes]
            if remove.any():
                result[remove] = False
                changed = True
        if not changed:
            return result


def extract2DSkeletonFromBinaryImage(binaryImage, threshold, *, mode="python"):
    """
    Extracts a 2D skeleton from a binary image.

    Both thinning passes use the same rule. The default is Zhang-Suen.

    Args:
        binaryImage (numpy.ndarray): A 2-D mask with black (zero) lines on a nonzero background.
        threshold (float): A threshold value used in the skeletonization process.
        mode: "portable" uses eight directional passes and float32 distances
            for comparison with MATLAB. "python" retains the original behavior.

    Returns:
        tuple: A tuple (fluxImage, skeletonImage, distImage, thin_boundary) where:
            fluxImage (numpy.ndarray): Unthresholded sum of outward flux samples computed from the distance transform.
            skeletonImage (numpy.ndarray): A binary image of the same size as binaryImage, 
            with 1's representing the skeleton.
            distImage (numpy.ndarray): A distance-transformed image of the same size as binaryImage.
            thin_boundary (numpy.ndarray): A thinned version of the binary image.

    -----------------------------------------------------
    This function is part of the Mid Level Vision Toolbox:
    http://www.mlvtoolbox.org

    Python Implementation: Aravind Narayanan
    Original MATLAB Implementation: Dirk Bernhardt-Walther
    Copyright: Dirk Bernhardt-Walther
    University of Toronto, Toronto, Ontario, Canada, 2024

    Contact: dirk.walther@gmail.com
    -----------------------------------------------------
    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

    Skeletonization package from earlier work of Morteza Rezanejad
    Check the https://github.com/mrezanejad/AOFSkeletons
    """
    image = np.asarray(binaryImage, dtype=bool)
    if image.ndim != 2 or not image.size:
        raise ValueError("binaryImage must be a nonempty 2-D image")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if mode not in ("python", "portable"):
        raise ValueError("mode must be 'python' or 'portable'")
    thin = _portable_thin if mode == "portable" else _thin
    # The default treats a solid black rectangle as having no boundary.
    # MATLAB treats it as a foreground component and thins it as usual.
    thin_boundary = ~thin(~image) if mode == "portable" or image.any() else image.copy()
    distances, indices = computeGradientVectorField(thin_boundary)
    if mode == "portable":
        distances = distances.astype(np.float32)
    samples = sample_sphere_2D(60)
    flux = computeAOF(distances, indices, samples, 1)
    skeleton = thin((flux > 0) & (flux >= threshold * len(samples)))

    min_size = max(int(0.025 * max(image.shape)), 1)
    if min_size > 1:
        labels, _ = ndimage.label(skeleton, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        skeleton &= sizes[labels] >= min_size
    return flux, skeleton, distances, thin_boundary
