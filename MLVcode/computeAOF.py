import numpy as np


def computeAOF(D, IDX, sphere_points, epsilon):
    """
    Compute the sum of outward flux samples at each eligible pixel.

    Parameters:
    D (array_like): Distance map computed with respect to the binary image.
    IDX (array_like): Zero-based, row-major indices from bwdist.
    sphere_points (array_like): Points on a sphere, used in the computation.
    epsilon (float): Sampling radius in pixels.

    Returns:
    array_like: Flux image, a 2D matrix with summed outward flux values computed
    from the gradient vector field of a binary image.

    -----------------------------------------------------
    Notes:
    This function is part of the skeletonization package based on earlier work by Morteza Rezanejad.
    Check the GitHub repository at https://github.com/mrezanejad/AOFSkeletons for more details.

    License:
    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program. If not, see <https://www.gnu.org/licenses/>.

    Author:
    Aravind Narayanan
    University of Toronto, Toronto, ON, 2024
    Contact: aravind [dot] narayanan [at] utoronto [dot] ca
    -----------------------------------------------------
    """
    D = np.asarray(D)
    IDX = np.asarray(IDX)
    normals = np.asarray(sphere_points, dtype=float)
    if D.ndim != 2 or D.shape != IDX.shape:
        raise ValueError("D and IDX must be matching 2-D arrays")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive radius")
    if (normals.ndim != 2 or normals.shape[1] != 2
            or not np.all(np.abs(normals) <= 1)):
        raise ValueError("sphere_points must be an N-by-2 array of unit circle samples")

    m, n = D.shape
    flux = np.zeros(D.shape, dtype=float)
    # Keep the original one-based pixel centers until indexing NumPy arrays.
    # At half-pixel offsets the order of addition matters before floor().
    i, j = np.ogrid[1:m+1, 1:n+1]
    valid = ((D > -1.5) & np.isfinite(D)
             & (i > epsilon) & (i < m - epsilon)
             & (j > epsilon) & (j < n - epsilon))
    # Bound intermediate arrays for multi-megapixel drawings. The nearest
    # boundary lookup still uses the full image, including across strips.
    strip_height = max(1, 65536 // max(1, n))
    for start in range(0, m, strip_height):
        rows, cols = np.nonzero(valid[start:start + strip_height])
        if not rows.size:
            continue
        rows += start
        i, j = rows + 1, cols + 1
        total = np.zeros(rows.size)
        for nx, ny in normals:
            px = i + epsilon * nx + 0.5
            py = j + epsilon * ny + 0.5
            ci = np.floor(px).astype(np.intp) - 1
            cj = np.floor(py).astype(np.intp) - 1
            nearest = IDX[ci, cj]
            dx, dy = nearest // n + 1 - px, nearest % n + 1 - py
            length = np.hypot(dx, dy)
            total += np.divide(dx * nx + dy * ny, length, out=np.zeros_like(length),
                               where=(length > 0) & (nearest >= 0))
        flux[rows, cols] = total
    return flux
