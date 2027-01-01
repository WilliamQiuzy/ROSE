"""Persistent inference modules, optical flow and video sampling."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import cv2
import numpy as np

from rose.engine.config import ROSEConfig
from rose.vision.perception.da3_wrapper import DA3Wrapper
from rose.vision.perception.fastsam_wrapper import FastSAMWrapper
from rose.vision.perception.sam3_multiplex_wrapper import (
    SAM3MultiplexSharedSessionManager,
    SAM3SharedMask,
)

logger = logging.getLogger(__name__)


class WarmModelPool:
    """Hold the three perception modules for one pipeline instance."""

    def __init__(self, config: ROSEConfig):
        self.config = config
        self._da3 = DA3Wrapper(config.da3)
        self._fastsam = FastSAMWrapper(config.fastsam)
        self._sam3 = SAM3MultiplexSharedSessionManager(config.sam3)

    def _flow_warp_skipped(
        self,
        frames: list[np.ndarray],
        sub_idx: list[int],
        sub_cache: dict[int, list[SAM3SharedMask]],
    ) -> dict[int, list[SAM3SharedMask]]:
        """Tier-4: fill skipped (non-keyframe) frames by WARPING the nearest
        keyframe's masks via dense optical flow (Farneback), instead of copying
        them.  This motion-compensates the mask to the object's new position, so
        the per-frame 3D centroid follows the real motion (no stair-step) — while
        still only running SAM3 on the keyframes (the launch-reducing win).
        Optical flow is computed at half resolution.
        """
        import cv2 as _cv2

        from rose.vision.perception.sam3_multiplex_wrapper import SAM3SharedMask

        n = len(frames)
        H, W = frames[0].shape[:2]
        gw, gh = max(1, W // 2), max(1, H // 2)
        grays = [
            _cv2.cvtColor(_cv2.resize(f, (gw, gh)), _cv2.COLOR_RGB2GRAY) for f in frames
        ]
        kf_of = {orig: i for i, orig in enumerate(sub_idx)}
        sub_set = set(sub_idx)
        gx = np.arange(gw, dtype=np.float32)[None, :]
        gy = np.arange(gh, dtype=np.float32)[:, None]
        out: dict[int, list[SAM3SharedMask]] = {}

        def _warp_one(fidx):
            # Per-frame Farneback flow + remap (independent across frames).
            kf = max((s for s in sub_idx if s <= fidx), default=sub_idx[0])
            src = sub_cache.get(kf_of[kf], [])
            if not src:
                return fidx, []
            # remap samples the source at destination + displacement.
            flow = _cv2.calcOpticalFlowFarneback(
                grays[fidx], grays[kf], None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mapx = gx + flow[..., 0]
            mapy = gy + flow[..., 1]
            warped = []
            for m in src:
                small = _cv2.resize(
                    m.mask.astype(np.uint8), (gw, gh), interpolation=_cv2.INTER_NEAREST
                )
                w = _cv2.remap(small, mapx, mapy, _cv2.INTER_NEAREST)
                wf = _cv2.resize(w, (W, H), interpolation=_cv2.INTER_NEAREST).astype(
                    bool
                )
                warped.append(
                    SAM3SharedMask(
                        run_id=m.run_id,
                        obj_id_local=m.obj_id_local,
                        mask=wf,
                        score=m.score,
                    )
                )
            return fidx, warped

        for fidx in sub_set:
            out[fidx] = sub_cache.get(kf_of[fidx], [])
        skipped = [f for f in range(n) if f not in sub_set]
        nw = int(getattr(self.config.sam3, "flow_warp_workers", 1) or 1)
        if nw > 1 and len(skipped) > 1:
            # Parallelize the independent per-frame flow (cv2 releases the GIL).
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(nw, len(skipped))) as _ex:
                for fidx, warped in _ex.map(_warp_one, skipped):
                    out[fidx] = warped
        else:
            for fidx in skipped:
                _, out[fidx] = _warp_one(fidx)
        return out

    @staticmethod
    def _dedup_anchor_detections(
        anchor_idxs: list[int],
        anchor_dets: dict[int, list],
        iou_thresh: float = 0.4,
        containment_iom: float = 0.7,
        use_gpu: bool = True,
        preserve_first: bool = False,
    ) -> list[dict]:
        """Greedy cross-anchor dedup.

        For each anchor in chronological order, keep its detections that don't
        match (bbox IoU + center proximity + mask containment) any already-kept
        object's most-recent appearance.  Crude but effective for typical videos
        with small inter-anchor camera motion.

        The mask-containment (IoM) check is the ROOT-CAUSE fix for fragmentation:
        FastSAM proposes one object as several nested part-masks; bbox-IoU misses
        the nesting so each part used to be seeded as a separate SAM3 object.
        """
        # Flatten detections in chronological (anchor) order, keep global index.
        # Precompute all pairwise mask intersections once on the GPU.
        # The greedy loop below applies the original thresholds in order.
        _flat = []  # (fidx, det)
        areas = []
        for fidx in anchor_idxs:
            for det in anchor_dets.get(fidx, []):
                area = float(
                    np.count_nonzero(det.mask)
                    if det.mask.dtype == np.bool_
                    else det.mask.sum()
                )
                if area >= 100:
                    _flat.append((fidx, det))
                    areas.append(area)
        # Pairwise INTERSECTION matrix only (exact integers via float32 matmul of
        # 0/1 masks, HW ≪ 2**24).  The IoM ratio + 0.7 threshold are computed in
        # float64 Python in the loop below — identical to the CPU path, so there is
        # NO float32-division boundary flip (unlike the old `_iom = _inter/_mina`).
        _inter_mat = None
        if use_gpu and containment_iom > 0 and len(_flat) > 1:
            try:
                import torch as _t

                _m = _t.from_numpy(
                    np.stack([d.mask for _, d in _flat]).astype(np.bool_, copy=False)
                ).cuda()
                _mf = _m.reshape(len(_flat), -1).float()
                _inter_mat = (
                    (_mf @ _mf.t()).round().long().cpu().numpy()
                )  # exact int [M, M]
                del _m, _mf
            except Exception as _e:
                logger.warning("GPU IoM precompute failed (CPU fallback): %s", _e)
                _inter_mat = None

        kept: list[
            dict
        ] = []  # each entry: {bbox_xywh_norm, mask, first_anchor, mask_area, last_seen, idx}

        def bbox_iou(a, b):
            ax1, ay1 = a[0], a[1]
            ax2, ay2 = a[0] + a[2], a[1] + a[3]
            bx1, by1 = b[0], b[1]
            bx2, by2 = b[0] + b[2], b[1] + b[3]
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                return 0.0
            ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            return inter / ua if ua > 0 else 0.0

        def center_dist(a, b):
            ac = (a[0] + a[2] / 2, a[1] + a[3] / 2)
            bc = (b[0] + b[2] / 2, b[1] + b[3] / 2)
            return ((ac[0] - bc[0]) ** 2 + (ac[1] - bc[1]) ** 2) ** 0.5

        for gi, (fidx, det) in enumerate(_flat):
            bbox = list(det.bbox_xywh_norm)
            area = areas[gi]
            # match against existing kept objects.  We use the LATEST bbox
            # of each kept object (not the first-seen one) to handle camera
            # motion: across 4-frame anchors, an object's bbox may drift
            # but should still be close to its position at the previous anchor.
            matched = False
            new_mask = (
                det.mask.astype(bool)
                if (containment_iom > 0 and _inter_mat is None)
                else None
            )
            for k in kept:
                if bbox_iou(bbox, k["last_bbox"]) >= iou_thresh:
                    k["last_seen"] = fidx
                    k["last_bbox"] = bbox  # update for next-anchor comparison
                    matched = True
                    break
                # Backup: small center distance also counts as same object
                # (handles cases where bbox aspect changed but center similar)
                if not preserve_first and center_dist(bbox, k["last_bbox"]) < 0.05:
                    # additional check: similar mask area (within 2x)
                    if 0.5 <= (area / max(k["mask_area"], 1)) <= 2.0:
                        k["last_seen"] = fidx
                        k["last_bbox"] = bbox
                        matched = True
                        break
                # ROOT-CAUSE FIX: mask containment — a nested part-proposal of
                # an already-kept object (one mask ≥containment_iom inside the
                # other) is the SAME physical object.  Keep the LARGER mask as
                # the representative so SAM3 is seeded on the whole object.
                if containment_iom > 0:
                    if _inter_mat is not None:
                        # GPU exact-integer intersection; ratio in float64 → identical
                        # to the CPU branch (no float32 boundary flip).
                        inter = float(_inter_mat[gi, k["idx"]])
                    else:
                        km = k["mask"].astype(bool)
                        inter = float(np.logical_and(new_mask, km).sum())
                    iom_val = (
                        inter / max(min(area, k["mask_area"]), 1.0)
                        if inter > 0
                        else 0.0
                    )
                    if iom_val >= containment_iom:
                        if area > k["mask_area"] and not preserve_first:
                            k["bbox_xywh_norm"] = bbox
                            k["last_bbox"] = bbox
                            k["mask"] = det.mask
                            k["mask_area"] = area
                            k["idx"] = (
                                gi  # representative det changed → update lookup index
                            )
                        k["last_seen"] = fidx
                        matched = True
                        break
            if not matched:
                kept.append(
                    {
                        "bbox_xywh_norm": bbox,
                        "last_bbox": bbox,
                        "mask": det.mask,
                        "first_anchor": fidx,
                        "mask_area": area,
                        "last_seen": fidx,
                        "idx": gi,
                    }
                )
        return kept

    def _extract_frames(
        self,
        video_path: Path,
    ) -> tuple[list[np.ndarray], Path, list[int], list, list[float]]:
        """Decode RGB samples in memory and keep their source frame indices."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frame_dir = Path(tempfile.mkdtemp(prefix="rose_warm_"))
        frames: list[np.ndarray] = []
        source_indices: list[int] = []
        timestamps_s: list[float] = []
        keyframe_paths: list = []
        save_idx = 0
        src_idx = 0
        target_fps = float(self.config.sampling.target_fps)
        max_frames = self.config.sampling.max_frames
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if source_fps <= 0:
            source_fps = target_fps
        sample_interval_s = 1.0 / target_fps if target_fps > 0 else 0.0
        next_sample_s = 0.0

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            src_t_s = src_idx / source_fps
            take = sample_interval_s == 0.0 or (src_t_s + 1e-9 >= next_sample_s)
            src_idx += 1
            if not take:
                continue
            if sample_interval_s > 0.0:
                while src_t_s + 1e-9 >= next_sample_s:
                    next_sample_s += sample_interval_s
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            source_indices.append(src_idx - 1)
            timestamps_s.append(src_t_s)
            # Skip JPEG writes during extraction — SAM3 receives PIL images
            # directly via set_video_frames(), no file I/O needed.  The
            # frame_dir is only used for crop images later.
            keyframe_paths.append((src_idx - 1, None))
            save_idx += 1
            if max_frames is not None and save_idx >= max_frames:
                break

        cap.release()
        logger.info(
            "Extracted %d frames (target_fps=%.1f) from %s",
            len(frames),
            target_fps,
            video_path.name,
        )
        return frames, frame_dir, source_indices, keyframe_paths, timestamps_s
