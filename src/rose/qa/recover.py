from __future__ import annotations

import cv2
import numpy as np


def appearance(image, b):
    """Robust patch descriptor. Use a central patch to reduce background contamination."""
    h, w = image.shape[:2]
    x, y, bw, bh = b
    l, r = np.rint(np.clip([x - 0.43 * bw, x + 0.43 * bw], 0, 1) * w).astype(int)
    t, d = np.rint(np.clip([y - 0.43 * bh, y + 0.43 * bh], 0, 1) * h).astype(int)
    if r <= l or d <= t:
        raise ValueError("Empty image patch")
    patch = cv2.resize(image[t:d, l:r], (32, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist(
        [lab], [0, 1, 2], None, [6, 6, 6], [0, 256, 0, 256, 0, 256]
    ).ravel()
    return (np.sqrt(hist / hist.sum()), hsv)
