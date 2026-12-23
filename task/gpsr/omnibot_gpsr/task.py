"""Generate RGB-D proposals and associate visual descriptions with pixels."""
from dataclasses import dataclass
import string

import cv2
import numpy as np


@dataclass
class Region:
    box: tuple
    crop: np.ndarray
    point: tuple
    label: bool
    red_fraction: float


def words(text):
    return set(text.lower().translate(str.maketrans(
        {c: ' ' for c in string.punctuation})).split())


def grounded(region, description, scene):
    """A scene caption alone cannot identify a particular object."""
    terms = words(description)
    if terms & {'not', 'no', 'blue', 'green', 'apple', 'ball', 'fruit', 'bottle'}:
        return False
    shapes = {'can', 'cans', 'tin', 'cylinder', 'cylindrical', 'soda', 'cola', 'coke'}
    identity = (terms & shapes or terms & {'stripe', 'stripes', 'striped'}
                or (terms & {'white'} and words(scene) & shapes))
    # Veto a hallucinated red object or a visually inconsistent label.
    return bool(identity and terms & {'red', 'coke', 'cola'} and
                region.label and region.red_fraction > 0.5)


def candidates(rgb, depth, k):
    """Propose saturated can bodies by shape and metric size, independent of hue."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    high = np.maximum(np.maximum(r, g), b)
    low = np.minimum(np.minimum(r, g), b)
    body = (high > 70) & (high > low * 2)
    white = (low > 100) & (np.abs(r-g) < 30) & (np.abs(r-b) < 30)
    mask = cv2.morphologyEx(body.astype('uint8'), cv2.MORPH_CLOSE,
                            np.ones((max(3, rgb.shape[0] // 24 | 1), 3), 'uint8'))
    for x, y, w, h in cv2.connectedComponentsWithStats(mask)[2][1:, :4]:
        if w < 8 or not 1.2 < h/w < 2.8:
            continue
        roi = np.s_[y:y+h, x:x+w]
        if body[roi].mean() < 0.40:
            continue
        valid = body[roi] & np.isfinite(depth[roi]) & (depth[roi] > 0)
        if valid.sum() < 20:
            continue
        z = float(np.median(depth[roi][valid]))
        if not (0.045 < w*z/k[0] < 0.09 and 0.08 < h*z/k[4] < 0.16):
            continue
        # A surface estimate, not a grasp pose.
        point = ((x+w/2-k[2])*z/k[0], (y+h/2-k[5])*z/k[4], z)
        margin = w // 2
        crop = rgb[max(0,y-margin):y+h+margin, max(0,x-margin):x+w+margin]
        # Ignore the silver lid, bottom rim and bright background at the edges.
        label = white[roi][h//4:9*h//10, w//5:4*w//5]
        has_band = label.mean(axis=1).max() >= 0.50
        red = ((r[roi] > g[roi]*2) & (r[roi] > b[roi]*2))[valid]
        yield Region((int(x), int(y), int(w), int(h)), crop, point, has_band, float(red.mean()))
