import numpy as np

from MLVcode.computeLength import _contours
from MLVcode.computeOrientation import _orientations


def _classify(junctions, contours, orientations):
    result = []
    for junction in junctions:
        p = np.asarray(junction["position"], dtype=float)
        pairs = list(zip(junction["contourIDs"], junction["segmentIDs"]))
        rays = []
        # Neighbors added at an endpoint count once. Do not walk onward
        # along the rest of the contour or alter the input detections.
        for c, s in pairs.copy():
            line = contours[c][s]
            dist1 = np.sum((p - line[:2]) ** 2)
            dist2 = np.sum((p - line[2:]) ** 2)
            # Both ends of a short segment may be within two pixels.
            if dist1 < 4 and dist1 <= dist2:
                rays.append(orientations[c][s] % 360)
                if s > 0 and (c, s - 1) not in pairs:
                    pairs.append((c, s - 1))
                    rays.append((orientations[c][s - 1] + 180) % 360)
            elif dist2 < 4:
                rays.append((orientations[c][s] + 180) % 360)
                if s + 1 < len(contours[c]) and (c, s + 1) not in pairs:
                    pairs.append((c, s + 1))
                    rays.append(orientations[c][s + 1] % 360)
            else:
                # Both rays point away from p. Image y increases downwards.
                for x, y in line.reshape(2, 2):
                    rays.append(np.degrees(np.arctan2(p[1] - y, x - p[0])) % 360)

        if len(rays) < 3:  # Ignore simple bends.
            continue
        rays = np.sort(rays)
        angles = (np.roll(rays, -1) - rays) % 360
        largest = angles.max()
        if len(angles) == 3:
            # Allow roundoff at both inclusive T boundaries, in degrees.
            tolerance = 1e-12
            if largest < 160 - tolerance:
                kind = "Y"
            elif largest > 200 + tolerance:
                kind = "Arrow"
            else:
                kind = "T"
        elif len(angles) == 4:
            kind = "X"
        else:
            kind = "Star"
        result.append({
            **junction,
            "contourIDs": [c for c, s in pairs],
            "segmentIDs": [s for c, s in pairs],
            "angles": angles,
            "minAngle": angles.min(),
            "maxAngle": largest,
            "type": kind,
        })
    return result


def computeJunctionAnglesTypes(junctions, vec_ld):
    """
    Computes the types and angles for the junctions and adds them to the junctions
    data structure.

    Parameters:
        junctions (list of dicts): The detected and cleaned up junctions.
        vec_ld (dict): The line drawing containing the participating segments.

    Returns:
        list of dicts: The same junctions with fields for types, minAngle, and maxAngle added.
                       Junction type is based on maxAngle 'a', categorized as:
                        - 'T': T junction - three rays: 160 <= a <= 200
                        - 'Arrow': arrow junctions - three rays: a > 200
                        - 'Y': Y junctions - three rays: a < 160
                        - 'X': X junctions - four rays.
                        - 'Star': Star junctions - more than four rays

    -----------------------------------------------------
    This function is part of the Mid Level Vision Toolbox:
    http://www.mlvtoolbox.org

    Python Implementation: Aravind Narayanan
    Original MATLAB Implementation: Dirk Bernhardt-Walther
    Copyright: Dirk Bernhardt-Walther
    University of Toronto, Toronto, Ontario, Canada, 2024

    Contact: dirk.walther@gmail.com
    -----------------------------------------------------
    """
    contours = _contours(vec_ld)
    return _classify(junctions, contours, _orientations(contours))
