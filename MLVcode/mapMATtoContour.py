import numpy as np
from scipy.spatial import cKDTree


def getIntersectionTangents(x1, y1, r1, x2, y2, r2):
    """Return both tangent points for circles at consecutive branch pixels."""
    dx, dy = x1 - x2, y1 - y2
    distance = np.hypot(dx, dy)
    if np.ndim(distance) == 0 and distance == 0:
        return x1, y1, x1, y1
    distance = np.where(distance == 0, 1.0, distance)
    cosine = (r2 - r1) / distance
    # No exact tangent exists when one circle encloses the other. Match
    # the reference's near-collinear approximation in this case.
    cosine = np.where(np.abs(cosine) > 1, cosine / (np.abs(cosine) + 1e-5), cosine)
    sine = np.sqrt(1 - cosine ** 2)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    scale = (r1 + r2) / (2 * distance)
    vx, vy = dx * scale, dy * scale
    return (mx + cosine * vx + sine * vy, my - sine * vx + cosine * vy,
            mx + cosine * vx - sine * vy, my + sine * vx + cosine * vy)


def getTangentPointsContour(contour, imsize):
    """Return two N-by-2 arrays and the corresponding flat skeleton indices."""
    x, y = np.ravel(contour["X"]), np.ravel(contour["Y"])
    radius = np.ravel(contour["Radius"] if "Radius" in contour else contour["R"])
    # The toolbox samples all nine combinations of small radius offsets.
    offsets = np.array([-0.1, 0.0, 0.1])
    r1 = radius[:-1, None] + offsets.repeat(3)
    r2 = radius[1:, None] + np.tile(offsets, 3)
    x1, y1, x2, y2 = getIntersectionTangents(
        x[:-1, None], y[:-1, None], r1, x[1:, None], y[1:, None], r2)
    indices = np.ravel_multi_index((x[:-1], y[:-1]), imsize).repeat(9)
    left = np.column_stack((x1.ravel(), y1.ravel()))
    right = np.column_stack((x2.ravel(), y2.ravel()))
    return left, right, indices


def mapMATtoContour(skeletalBranches, imgLD, skeletonImageWithRating):
    """
    Maps property scores computed on the Medial Axis Transform (MAT) back to a line drawing image.

    This function takes scores computed on the MAT and maps them back to the corresponding contours
    in a line drawing image. If a line drawing contour corresponds to two medial axis branches, the 
    function computes the maximum of the two scores for mapping.

    Args:
        skeletalBranches: Branches traced from the skeleton representation.
        imgLD (numpy.ndarray): The binary line drawing image.
        skeletonImageWithRating (numpy.ndarray): The 2D matrix of the skeleton image with MAT-based scores.

    Returns:
        numpy.ndarray: A binary line drawing image with property scores mapped from the skeleton image 
                       with MAT-based scores.

    Notes:
    - The function is designed to work with properties computed on the Medial Axis Transform (MAT) 
      of a line drawing.
    - If there are two medial axis branches around a line drawing contour, the function chooses the 
      maximum score between the two for mapping.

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
    along with this program. If not, see <https://www.gnu.org/licenses/>.
    """
    image = np.asarray(imgLD)
    if image.ndim == 3:
        image = np.any(image[:, :, :3] != 0, axis=2)
    ratings = np.asarray(skeletonImageWithRating)
    if image.ndim != 2 or ratings.shape != image.shape:
        raise ValueError("Line drawing and skeleton ratings must have matching image sizes")
    pixels = np.argwhere(image == 0)
    result = np.zeros(image.shape)
    for branch in skeletalBranches:
        left, right, indices = getTangentPointsContour(branch, image.shape)
        if not indices.size:
            continue
        points = np.vstack((left, right))
        indices = np.tile(indices, 2)
        # Restrict the search to the four-pixel neighborhood of this branch.
        distances, near = cKDTree(points).query(pixels, distance_upper_bound=4)
        matched = distances < 4
        rows, cols = pixels[matched].T
        scores = ratings.ravel()[indices[near[matched]]]
        result[rows, cols] = np.maximum(result[rows, cols], scores)
    return result
