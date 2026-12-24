"""Sparse SAM3.1 tracking and an explicitly separate CPU diagnostic backend."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .sam3_multiplex_wrapper import SAM3SharedMask


def mask_iou(left, right, cuda: bool):
    """Single batched product, outside bf16 autocast to preserve pixel counts."""
    if not left or not right:
        return np.zeros((len(left), len(right)), dtype=np.float32)
    with torch.autocast("cuda", enabled=False):

        def matrix(items):
            masks = torch.from_numpy(np.stack(items))
            return masks.to("cuda" if cuda else "cpu").flatten(1).float()

        a, b = matrix(left), matrix(right)
        inter = a @ b.T
        union = a.sum(1)[:, None] + b.sum(1) - inter
        return (inter / union.clamp_min(1)).cpu().numpy()


def area_floor(detections, configured):
    """Keep the configured area gate unless the whole scene is below it."""
    maximum = max(
        (
            np.count_nonzero(d.mask) / d.mask.size
            for batch in detections.values()
            for d in batch
        ),
        default=0.0,
    )
    return maximum / 4 if 0 < maximum < configured else configured


def discoveries(proposals, cache, config, *, cuda=True, dedup=None, min_fraction=None):
    """Eq. 2 on the matching SAM frame. Respect total, active and per-frame caps."""
    sc = config.sam3
    if min_fraction is None:
        min_fraction = sc.discovery_min_mask_frac
    used = {m.obj_id_local for row in cache.values() for m in row}
    budget = min(
        sc.max_discovery_total or np.inf,
        max(0, sc.max_active_tracks - len(used)) if sc.max_active_tracks else np.inf,
    )
    novel = {}
    for t, items in sorted(proposals.items()):
        if budget <= 0:
            break
        candidates = [
            x for x in items if x["mask_area"] >= min_fraction * x["mask"].size
        ]
        if not candidates:
            continue
        scores = mask_iou(
            [x["mask"] for x in candidates], [m.mask for m in cache.get(t, [])], cuda
        )
        novel[t] = [
            item
            for item, row in zip(candidates, scores, strict=True)
            if not row.size or row.max() < config.fastsam.discovery_iou_thresh
        ]

    if dedup is not None:
        # Only suppress another *novel* prompt. A FastSAM box seen previously
        # does not imply that SAM has kept its object in the current frame.
        filtered = {i: [x["detection"] for x in items] for i, items in novel.items()}
        objects = dedup(
            sorted(filtered),
            filtered,
            sc.cross_anchor_iou_thresh,
            sc.seed_containment_iom,
            use_gpu=cuda,
            preserve_first=True,
        )
        novel = {}
        for obj in objects:
            novel.setdefault(obj["first_anchor"], []).append(obj)

    selected = {}
    for t, items in sorted(novel.items()):
        if budget <= 0:
            break
        picked = []
        for item in items:
            y, x = np.nonzero(item["mask"])
            if not len(x):
                continue
            h, w = item["mask"].shape
            picked.append((float(x.mean()) / w, float(y.mean()) / h))
            budget -= 1
            if budget <= 0 or (
                sc.max_discovery_per_frame and len(picked) >= sc.max_discovery_per_frame
            ):
                break
        if picked:
            selected[t] = picked
    return selected


def recover_large_proposal(indices, detections, overflow, overlap, *, cuda=True):
    """Reconsider one repeatedly observed foreground candidate in a sparse scene."""
    if sum(bool(row) for row in detections.values()) > 1:
        return False
    for j in range(len(indices) - 1):
        left, right = overflow.get(j, []), overflow.get(j + 1, [])
        if not left or not right:
            continue
        matrix = mask_iou([d.mask for d in left], [d.mask for d in right], cuda)
        matches = [
            (d.score, -i, d) for i, d in enumerate(left) if matrix[i].max() >= overlap
        ]
        if matches:
            # Keep the earlier box in its own frame. The second observation is
            # evidence for admission only and must not leak into its geometry.
            detections[indices[j]].insert(0, max(matches)[2])
            return True
    return False


def seed_rechecks(detections, initial, num_ids, recover_seeds):
    """Repeat only the original prompts after a partial grounding failure.

    Counts trigger a check, never a new ID. The normal discovery gate compares
    actual masks at this timestamp before any point is added.
    """
    if not num_ids:
        return detections
    if not recover_seeds or num_ids >= len(initial):
        return []
    # Dedup retains the original mask object (including preserve_first).
    seeded = {id(obj["mask"]) for obj in initial}
    return [d for d in detections if id(d.mask) in seeded]


def track_multiplex(
    pool,
    frames,
    stats,
    *,
    rediscover=False,
    relative_area=False,
    recover_large=False,
    recover_seeds=False,
):
    """One session. FastSAM proposals and SAM3 memory use the same sparse clock."""
    sc = pool.config.sam3
    sam = pool._sam3
    start = perf_counter()
    anchor = set(range(0, len(frames), sc.anchor_stride))
    discovery = set(range(0, len(frames), sc.full_propagation_stride))
    indices = sorted(anchor | discovery)
    with torch.autocast("cuda", enabled=False):
        overflow = {} if recover_large else None
        result = pool._fastsam.detect_batch(
            [frames[i] for i in indices], large_candidates=overflow
        )
        dets = dict(zip(indices, result, strict=True))
        if overflow is not None:
            stats["large_proposal_recovered"] = recover_large_proposal(
                indices, dets, overflow, sc.cross_anchor_iou_thresh
            )
            del overflow
        stats["fastsam_s"] = perf_counter() - start
        # With preserve_first, later frames cannot change any earlier seed.
        # Revisit the remaining detections after propagation when requested.
        seed_indices = indices
        if rediscover:
            seed_indices = [
                next(
                    (
                        i
                        for i in indices
                        if any(np.count_nonzero(det.mask) >= 100 for det in dets[i])
                    ),
                    indices[0],
                )
            ]
        objects = pool._dedup_anchor_detections(
            seed_indices,
            dets,
            sc.cross_anchor_iou_thresh,
            sc.seed_containment_iom,
            use_gpu=True,
            preserve_first=True,
        )
    if not objects:
        return {}
    first = min(x["first_anchor"] for x in objects)
    # A later larger overlapping proposal must never supply an earlier frame's box.
    initial = [x for x in objects if x["first_anchor"] == first]
    if sc.max_init_masks:
        initial = initial[: sc.max_init_masks]
    boxes = [x["bbox_xywh_norm"] for x in initial[: sc.max_active_tracks or None]]
    sam.set_video_frames(frames)
    try:
        sam.add_bboxes_batch(boxes, frame_idx=first)
        sam.propagate_new_objects(start_frame=first)
        cache = {i: list(sam.propagate_all(i)) for i in range(len(frames))}
        stats["seed_boxes"] = len(boxes)
        stats["initial_ids"] = len(
            {m.obj_id_local for row in cache.values() for m in row}
        )
        metadata = sam._predictor._get_session(sam._session_id)["state"][
            "tracker_metadata"
        ]
        sam._next_obj_id = max(sam._next_obj_id, int(metadata["max_obj_id"]) + 1)
        area = (
            area_floor(dets, sc.discovery_min_mask_frac)
            if relative_area
            else sc.discovery_min_mask_frac
        )
        stats["discovery_area_fraction"] = area
        late = {}
        if rediscover:
            for i in indices:
                if i >= first:
                    candidates = dets[i]
                    if i == first:
                        candidates = seed_rechecks(
                            candidates,
                            initial[: len(boxes)],
                            stats["initial_ids"],
                            recover_seeds,
                        )
                    late[i] = [
                        {
                            "mask": d.mask,
                            "mask_area": np.count_nonzero(d.mask),
                            "detection": d,
                        }
                        for d in candidates
                    ]
        else:
            for obj in objects:
                i = obj["first_anchor"]
                if i > first:
                    late.setdefault(i, []).append(obj)
        with torch.autocast("cuda", enabled=False):
            selected = discoveries(
                late,
                cache,
                pool.config,
                dedup=pool._dedup_anchor_detections if rediscover else None,
                min_fraction=area,
            )
        new = {}
        for i, points in selected.items():
            for point in points:
                oid = sam.add_object_point(i, point)
                sam._obj_id_to_run_id[oid] = 1
                new[oid] = i
        stats["late_prompts"] = len(new)
        stats["first_anchor_points"] = len(selected.get(first, ()))
        if new:
            window = sc.discovery_backward_window // sc.sam3_propagate_stride
            sam.propagate_discoveries(new, window)
            cache = {i: list(sam.propagate_all(i)) for i in range(len(frames))}
        sam.tracking_scores(cache, new)
        return cache
    finally:
        sam.end_all_runs()


def track_cpu(pool, frames, stats):
    """Local diagnostic only. Match real FastSAM masks on consecutive sparse frames."""
    from scipy.optimize import linear_sum_assignment

    start = perf_counter()
    batches = pool._fastsam.detect_batch(frames)
    stats["fastsam_s"] = perf_counter() - start
    out, previous, next_id = {}, [], 0
    for i, dets in enumerate(batches):
        dets = dets[: pool.config.sam3.max_active_tracks or None]
        reuse = {}
        if previous and dets:
            iou = mask_iou(
                [m.mask for m in previous], [m.mask for m in dets], cuda=False
            )
            rows, cols = linear_sum_assignment(-iou)
            reuse = {
                c: previous[r].obj_id_local
                for r, c in zip(rows, cols)
                if iou[r, c] >= pool.config.fastsam.discovery_iou_thresh
            }
        previous = []
        for j, det in enumerate(dets):
            if j not in reuse:
                reuse[j] = next_id
                next_id += 1
            previous.append(SAM3SharedMask(0, reuse[j], det.mask, det.score))
        out[i] = previous
    return out
