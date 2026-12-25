"""Short image-plane histories for masks with insufficient depth support."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class Sample:
    frame: int
    box: tuple[int, int, int, int]  # inclusive top, left, bottom, right
    score: float
    node: int | None


def usable_misses(misses, config):
    """Discard tiny and fragmented masks before releasing the full frame."""
    for det, box in misses:
        if not isfinite(det.score) or det.score < config.sam3.score_threshold_detection:
            continue
        y, x, b, r = box
        pixels = (b - y + 1) * (r - x + 1)
        floor = max(config.fusion.min_image_mask_fraction * det.mask.size, 0.2 * pixels)
        if pixels < floor:
            continue
        patch = det.mask[y : b + 1, x : r + 1]
        if np.count_nonzero(patch) >= floor:
            yield (det.run_id, det.local_obj_id), box, float(det.score)


def _iou(a, b):
    y, x, bottom, right = a
    v, u, low, end = b
    area = (bottom - y + 1) * (right - x + 1)
    other = (low - v + 1) * (end - u + 1)
    shared = max(0, min(bottom, low) - max(y, v) + 1) * max(
        0, min(right, end) - max(x, u) + 1
    )
    return shared / (area + other - shared)


def _consistent(a, b):
    # Compare actual tracker observations. A stale flow box can be disjoint
    # from the next observation even for a correctly associated moving object.
    for axis in (0, 1):
        s = a[axis + 2] - a[axis] + 1
        t = b[axis + 2] - b[axis] + 1
        delta = abs(a[axis] + s / 2 - b[axis] - t / 2)
        if max(s, t) > 3 * min(s, t) or delta > 1.5 * max(s, t):
            return False
    return True


def _segments(rows, keys):
    """Require continuous support bracketed by two actual tracker samples."""
    start = last = None
    for i, row in enumerate(rows):
        if row.frame not in keys:
            continue
        if last is not None and (
            row.frame - rows[last].frame != i - last
            or not _consistent(rows[last].box, row.box)
        ):
            if start != last:
                yield rows[start : last + 1]
            start = None
        if start is None:
            start = i
        last = i
    if start != last:
        yield rows[start : last + 1]


class ImageTracks:
    def __init__(self):
        self.histories = defaultdict(list)
        self.merged = {}

    def observe(self, frame, misses, candidates, mapping):
        for key, box, score in misses:
            self.histories[key].append(Sample(frame, box, score, None))
        for c in candidates:
            key = (c.run_id, c.local_obj_id)
            self.histories[key].append(Sample(frame, c.bbox, c.score, mapping[key]))

    def _resolve(self, node):
        while node in self.merged:
            node = self.merged[node]
        return node

    def select(self, builder, tracks, keys):
        """Link only through actual tracker IDs, including fusion and later ReID."""
        cfg = builder.config.fusion
        if not self.histories:
            return
        retained = {t["object_id"] for t in tracks}
        covered = defaultdict(list)
        for node in retained:
            for obs in builder._tracks[node].observations:
                covered[obs.frame_idx].append(obs.bbox)
        proposals = []
        for rows in self.histories.values():
            if all(r.node is not None for r in rows):
                continue
            for span in _segments(rows, keys):
                if len(span) < cfg.min_track_observations:
                    continue
                actual = [r for r in span if r.frame in keys]
                if all(r.node is not None for r in span):
                    continue
                nodes = {self._resolve(r.node) for r in span if r.node is not None}
                if len(nodes) > 1:
                    continue
                node = next(iter(nodes & retained), None)
                anchor = max(actual, key=lambda r: r.score)
                proposals.append((len(actual), anchor, node, span))

        proposals.sort(key=lambda p: (-p[0], -p[1].score, -len(p[3])))
        count = 0
        for _, anchor, node, span in proposals:
            if count >= cfg.max_image_tracks:
                break
            # Suppress duplicate proposals from parallel runs. Only compare
            # frames where this history would add image evidence.
            extra = [r for r in span if r.node is None]
            if node is not None:
                present = {o.frame_idx for o in builder._tracks[node].observations}
                extra = [r for r in extra if r.frame not in present]
            if not extra:
                continue
            redundant = sum(
                any(_iou(r.box, b) > 0.7 for b in covered[r.frame]) for r in extra
            )
            if redundant * 2 >= len(extra):
                continue
            count += 1
            for r in extra:
                covered[r.frame].append(r.box)
            yield count, node, anchor, span


def _match(frames, anchor, i, predicted):
    """Search within half a box of the prediction when optical flow drifts."""
    y, x, b, r = anchor.box
    template = frames[anchor.frame][y : b + 1, x : r + 1]
    y, x, b, r = predicted
    h, w = b - y + 1, r - x + 1
    top, left = max(0, y - h // 2), max(0, x - w // 2)
    region = frames[i][top : b + 1 + h // 2, left : r + 1 + w // 2]
    scale = min(1.0, 64 / max(w, h))
    if min(w, h) * scale < 8:
        return None

    def gray(rgb, width, height):
        small = cv2.resize(rgb, (round(width * scale), round(height * scale)))
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    ref = gray(template, w, h)
    if ref.std() < 8:
        return None
    target = gray(region, region.shape[1], region.shape[0])
    corr = cv2.matchTemplate(target, ref, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(corr)
    if peak < 0.85:
        return None
    # Reject repeated patterns with a second, spatially distinct match.
    dy, dx = ref.shape[0] // 4, ref.shape[1] // 4
    corr[max(0, v - dy) : v + dy + 1, max(0, u - dx) : u + dx + 1] = -1
    if corr.max() > peak - 0.05:
        return None
    y = top + min(round(v / scale), region.shape[0] - h)
    x = left + min(round(u / scale), region.shape[1] - w)
    return y, x, y + h - 1, x + w - 1


def _between(a, b, t):
    return tuple(round(x + t * (y - x)) for x, y in zip(a, b))


def _positions(span, frames, times, keys):
    # Only the image box may be interpolated, never a metric observation.
    anchors = [r for r in span if r.frame in keys]
    boxes = {r.frame: (r.box, "tracker") for r in anchors}
    for a, b in pairwise(anchors):
        for i in range(a.frame + 1, b.frame):
            d = (times[i] - times[a.frame]) / (times[b.frame] - times[a.frame])
            predicted = _between(a.box, b.box, d)
            flow = span[i - span[0].frame].box
            if _iou(flow, predicted) >= 0.65:
                boxes[i] = flow, "flow"
            else:
                match = _match(frames, a if d < 0.5 else b, i, predicted)
                if match is not None:
                    boxes[i] = match, "appearance"
    known = sorted(boxes)
    for a, b in pairwise(known):
        for i in range(a + 1, b):
            d = (times[i] - times[a]) / (times[b] - times[a])
            boxes[i] = _between(boxes[a][0], boxes[b][0], d), "interpolated"
    return boxes


def serialize(span, frames, times, keys):
    boxes = _positions(span, frames, times, keys)
    for row in span:
        i = row.frame
        h, w = frames[i].shape[:2]
        box, source = boxes[i]
        y, x, b, r = box
        yield {
            "frame": i,
            "t": float(times[i]),
            "xyxy": [x / w, y / h, (r + 1) / w, (b + 1) / h],
            "source": source,
            "score": row.score if source == "tracker" else None,
        }
