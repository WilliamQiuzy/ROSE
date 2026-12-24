from __future__ import annotations

import cv2
import numpy as np


def step(prev, cur):
    if prev.shape != cur.shape:
        raise ValueError("Resolution changed")
    h, w = prev.shape
    p = cv2.goodFeaturesToTrack(prev, 520, 0.005, 6)
    y, x = np.mgrid[8 : h - 5 : 14, 8 : w - 5 : 14]
    a = np.stack((x.ravel(), y.ravel()), axis=1).astype(np.float32)
    if p is not None:
        a = np.vstack((a, p.reshape(-1, 2)))
    cfg = {
        "winSize": (19, 19),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.025),
    }
    if len(a) < 3:
        return np.zeros((0, 4), np.float32)
    b, ok, er = cv2.calcOpticalFlowPyrLK(prev, cur, a, None, **cfg)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(cur, prev, b, None, **cfg)
    inside = ((b > 1) & (b < [w - 1, h - 1])).all(1)
    keep = (
        ((ok & valid).ravel() > 0)
        & inside
        & (np.linalg.norm(a - back, axis=1) < 1.5)
        & (er.ravel() < 42)
    )
    return np.hstack((a[keep], b[keep])) / np.array([w, h, w, h], np.float32)


def predict(bank, box, a, b):
    """Advect a center without changing object scale. Forward and backward are separate."""
    x = np.array(box[:2], float)
    radius = np.maximum(0.43 * np.asarray(box[2:]), 0.021)
    direction = 1 if b > a else -1
    for i in range(a, b, direction):
        z = bank[i] if direction == 1 else bank[i - 1][:, [2, 3, 0, 1]]
        near = (np.abs(z[:, :2] - x) < radius).all(1)
        if near.sum() < 3:
            return None
        step = z[near, 2:] - z[near, :2]
        x += np.median(step, axis=0)
        if np.any((x < 0) | (x > 1)):
            return None
    return x
