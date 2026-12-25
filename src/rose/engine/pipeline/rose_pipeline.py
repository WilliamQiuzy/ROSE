"""Lift observations, associate instances and maintain track geometry."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np

from rose.engine.config.rose_config import ROSEConfig
from rose.reasoning.tokens.geometry_tokens import (
    build_centroid_token,
    build_shape_token,
)
from rose.reasoning.tokens.patch_tokenizer import mask_to_patch_tokens
from rose.reasoning.tokens.step_encoding import STEPToken
from rose.reasoning.tokens.temporal_tokens import TemporalToken

RunKey = tuple[Hashable, Hashable]


# ── Deep re-ID embedder (DINOv2) ─────────────────────────────────────────────
# A single-best-crop DINOv2 embedding is a far more discriminative object
# appearance descriptor than the raw-pixel crop cosine the pipeline used (which
# false-merged on color alone in blurry scenes).  Loaded lazily + cached so it
# costs one ~3 s load per process and ~0.3 s / video for the embeddings.
_REID_STATE: dict[str, object] = {}


def _get_reid_embedder(model_name: str, checkpoint=None):
    if _REID_STATE.get("name") == (model_name, checkpoint) and "model" in _REID_STATE:
        return _REID_STATE["model"], _REID_STATE["mean"], _REID_STATE["std"]
    import timm  # local import: only loaded when re-ID merge is enabled
    import torch

    kwargs = {"checkpoint_path": str(checkpoint)} if checkpoint is not None else {}
    model = timm.create_model(
        model_name, pretrained=checkpoint is None, num_classes=0, **kwargs
    ).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    cfg = timm.data.resolve_model_data_config(model)
    dev = next(model.parameters()).device
    mean = torch.tensor(cfg["mean"]).view(3, 1, 1).to(dev)
    std = torch.tensor(cfg["std"]).view(3, 1, 1).to(dev)
    _REID_STATE.update(
        name=(model_name, checkpoint),
        model=model,
        mean=mean,
        std=std,
        size=cfg["input_size"][-1],
    )
    return model, mean, std


@dataclass(frozen=True)
class FastLocalDetection:
    """One SAM3 detection from a single run in one frame."""

    run_id: Hashable
    local_obj_id: Hashable
    mask: np.ndarray  # (H, W) bool
    score: float = 1.0


@dataclass(frozen=True)
class FastFrameInput:
    """Per-frame inputs required by ROSE Step 4+.

    Attributes:
        frame_idx: Frame index.
        depth_t: DA3 depth map (H, W), meters.
        K_t: Camera intrinsics (3, 3).
        T_wc_t: DA3 world->camera transform (4, 4).
        detections: SAM3 detections from all active runs for this frame.
        depth_conf_t: DA3 depth confidence map (H, W), values in [0, 1].
            When None, all pixels are trusted (equivalent to ones_like(depth_t)).
        depth_is_metric: Whether depth_t is in absolute metres (True) or
            relative/arbitrary scale (False).  When False, max_extent
            filtering is skipped since the threshold is meaningless.
    """

    frame_idx: int
    depth_t: np.ndarray
    K_t: np.ndarray
    T_wc_t: np.ndarray
    detections: Sequence[FastLocalDetection]
    depth_conf_t: np.ndarray | None = None
    depth_is_metric: bool = True
    timestamp_s: float = 0.0  # Physical timestamp in seconds from video start


@dataclass(frozen=True)
class _FrameObservation:
    frame_idx: int
    timestamp_s: float
    step: STEPToken
    mask_center_2d: tuple[float, float] = (0.5, 0.5)  # normalized (cx, cy) in [0,1]
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # (rmin, cmin, rmax, cmax) pixels
    score: float = 0.0


@dataclass
class _TrackState:
    track_id: int
    observations: list[_FrameObservation] = field(default_factory=list)
    status: str = "active"  # active|lost|archived
    missing_streak: int = 0
    last_seen_t: int | None = None
    last_centroid: np.ndarray | None = None

    def observe(
        self,
        frame_idx: int,
        timestamp_s: float,
        step: STEPToken,
        centroid: np.ndarray,
        mask_center_2d: tuple[float, float] = (0.5, 0.5),
        bbox: tuple[int, int, int, int] = (0, 0, 0, 0),
        score: float = 0.0,
    ) -> None:
        if self.status == "archived":
            raise RuntimeError(
                f"Bug: observe() called on archived track {self.track_id}. "
                f"Archived tracks must not be re-identified."
            )
        self.observations.append(
            _FrameObservation(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                step=step,
                score=score,
                mask_center_2d=mask_center_2d,
                bbox=bbox,
            )
        )
        self.last_seen_t = frame_idx
        self.last_centroid = centroid
        self.status = "active"
        self.missing_streak = 0

    def miss(self, cfg: ROSEConfig) -> None:
        if self.status == "archived":
            return
        self.missing_streak += 1
        if (
            self.missing_streak
            >= cfg.fusion.lost_patience + cfg.fusion.archive_patience
        ):
            self.status = "archived"
        elif self.missing_streak >= cfg.fusion.lost_patience:
            self.status = "lost"


@dataclass(frozen=True)
class _Candidate:
    run_id: Hashable
    local_obj_id: Hashable
    mask: np.ndarray
    score: float
    centroid_xyz: np.ndarray
    step: STEPToken
    mask_center_2d: tuple[float, float] = (0.5, 0.5)
    bbox: tuple[int, int, int, int] = (
        0,
        0,
        0,
        0,
    )  # (rmin, cmin, rmax, cmax) for fast overlap check


class ROSEPipeline:
    """Associate local detections in a common metric coordinate frame."""

    use_patch_tokens = True
    windowed_lifting = False

    def __init__(self, config: ROSEConfig | None = None):
        self.config = config or ROSEConfig()
        self.reset()

    def reset(self) -> None:
        self._next_global_id = 0
        self._local_to_global: dict[RunKey, int] = {}
        self._tracks: dict[int, _TrackState] = {}
        self._ego_poses_cw: dict[int, np.ndarray] = {}
        self._frame_timestamps: dict[int, float] = {}  # frame_idx → timestamp_s
        self._latest_frame_idx: int | None = None

    def compute_candidates(self, frame: FastFrameInput, *, depth_misses=None):
        """PURE per-frame work (Step 4): backproject each mask → 3D + STEP tokens.

        Does NOT mutate any shared pipeline state (_tracks / _local_to_global /
        global-id counter) — all of that happens in the SEQUENTIAL fuse+observe
        pass in process_frame. Therefore this is safe to run across frames IN
        PARALLEL (a thread pool). The heavy numpy here (np.nonzero / gather /
        K_inv@uv1 matmul / np.percentile / mask_to_patch_tokens) releases the
        GIL, so threading gives real multi-core speedup. Returns (T_cw_t, candidates).
        """
        T_cw_t = np.linalg.inv(frame.T_wc_t)
        K_inv = np.linalg.inv(frame.K_t.astype(np.float64))
        depth_t = frame.depth_t
        depth_conf_t = frame.depth_conf_t
        depth_ok = np.isfinite(depth_t) & (depth_t > 0.0)
        if depth_conf_t is not None:
            depth_ok &= depth_conf_t >= self.config.depth_filter.conf_thresh
        candidates = self._build_candidates(
            frame,
            T_cw_t,
            K_inv,
            frame_ctx={"depth_ok": depth_ok},
            depth_misses=depth_misses,
        )
        return T_cw_t, candidates

    def process_frame(self, frame: FastFrameInput, precomputed=None) -> None:
        """Process one frame (Step 4-7).

        If *precomputed* = (T_cw_t, candidates) is supplied (from a PARALLEL
        compute_candidates pass), the per-frame backprojection is skipped here and
        only the SEQUENTIAL, order-dependent fuse + observe + miss runs — keeping
        track-state updates deterministic while the heavy lift was parallelised.
        """
        self._latest_frame_idx = frame.frame_idx
        if precomputed is not None:
            T_cw_t, candidates = precomputed
        else:
            T_cw_t, candidates = self.compute_candidates(frame)
        self._ego_poses_cw[frame.frame_idx] = T_cw_t
        self._frame_timestamps[frame.frame_idx] = frame.timestamp_s
        winners = self._fuse_candidates(
            frame.frame_idx, candidates, frame.depth_is_metric
        )

        touched: set[int] = set()

        for gid, cand in winners.items():
            state = self._tracks.setdefault(gid, _TrackState(track_id=gid))
            state.observe(
                frame.frame_idx,
                frame.timestamp_s,
                cand.step,
                cand.centroid_xyz,
                mask_center_2d=cand.mask_center_2d,
                bbox=cand.bbox,
                score=cand.score,
            )
            touched.add(gid)

        for gid, state in self._tracks.items():
            if gid not in touched:
                state.miss(self.config)

    @staticmethod
    def _center_to_position_9(center: tuple[float, float]) -> str:
        """Map normalized (cx, cy) to a 9-way image position label."""
        cx, cy = center
        if cx < 1 / 3:
            col = "left"
        elif cx > 2 / 3:
            col = "right"
        else:
            col = "center"

        if cy < 1 / 3:
            row = "top"
        elif cy > 2 / 3:
            row = "bottom"
        else:
            row = "center"

        if row == "center" and col == "center":
            return "center"
        if row == "center":
            return col
        if col == "center":
            return row
        return f"{row}-{col}"

    def _build_candidates(
        self,
        frame: FastFrameInput,
        T_cw_t: np.ndarray,
        K_inv: np.ndarray,
        frame_ctx: dict | None = None,
        depth_misses=None,
    ) -> list[_Candidate]:
        out: list[_Candidate] = []
        for det in frame.detections:
            # Score filtering is done in Step 3 (SAM3 wrapper);
            # Step 4 only applies geometric filters (conf/min_points/max_extent).
            mask = det.mask.astype(bool, copy=False)
            bounds = None
            if (
                self.windowed_lifting
                and mask.ndim == 2
                and mask.shape == frame.depth_t.shape
            ):
                import cv2

                # Keep the full mask for fusion and use its original extent for
                # the crop, including any pixels rejected by the depth gate.
                x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
                if not w or not h:
                    continue
                bounds = (y, x, y + h - 1, x + w - 1)
            points_world = self._backproject_mask_points(
                mask=mask,
                depth_t=frame.depth_t,
                K_inv=K_inv,
                T_cw_t=T_cw_t,
                depth_conf_t=frame.depth_conf_t,
                frame_depth_ok=(frame_ctx.get("depth_ok") if frame_ctx else None),
                bounds=bounds,
            )
            if points_world.shape[0] < self.config.depth_filter.min_points:
                if depth_misses is not None and bounds is not None:
                    depth_misses.append((det, bounds))
                continue

            shape = build_shape_token(points_world)
            # max_extent filter only meaningful with metric depth;
            # relative depth has arbitrary scale → skip to avoid false rejection.
            if frame.depth_is_metric:
                extents = np.array(
                    [
                        shape.x_max - shape.x_min,
                        shape.y_max - shape.y_min,
                        shape.z_max - shape.z_min,
                    ],
                    dtype=float,
                )
                if np.any(extents > self.config.depth_filter.max_extent):
                    continue

            # 2D mask bbox (normalized) for image-position descriptor.
            if bounds is not None:
                rmin, cmin, rmax, cmax = bounds
            else:
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                rmin, rmax = np.argmax(rows), mask.shape[0] - 1 - np.argmax(rows[::-1])
                cmin, cmax = np.argmax(cols), mask.shape[1] - 1 - np.argmax(cols[::-1])
            _h, _w = mask.shape[:2]
            _cx = float((cmin + cmax) / 2) / _w
            _cy = float((rmin + rmax) / 2) / _h

            centroid = build_centroid_token(points_world)

            patch_tokens = (
                mask_to_patch_tokens(
                    mask,
                    grid_size=self.config.step.grid_size,
                    iou_threshold=self.config.step.iou_threshold,
                )
                if self.use_patch_tokens
                else []
            )
            step = STEPToken(
                patch_tokens=patch_tokens,
                centroid=centroid,
                shape=shape,
                temporal=TemporalToken(
                    t_start=frame.timestamp_s, t_end=frame.timestamp_s
                ),
            )

            out.append(
                _Candidate(
                    run_id=det.run_id,
                    local_obj_id=det.local_obj_id,
                    mask=mask,
                    score=float(det.score),
                    centroid_xyz=np.array(
                        [centroid.x, centroid.y, centroid.z], dtype=float
                    ),
                    step=step,
                    mask_center_2d=(_cx, _cy),
                    bbox=(int(rmin), int(cmin), int(rmax), int(cmax)),
                )
            )
        return out

    def _fuse_candidates(
        self,
        frame_idx: int,
        candidates: Sequence[_Candidate],
        depth_is_metric: bool = True,
    ) -> dict[int, _Candidate]:
        if not candidates:
            return {}

        # Reuse the pairwise mask IoU matrix across fusion decisions.
        iou_matrix = None
        have_cross_run = len({c.run_id for c in candidates}) > 1
        try:
            import torch

            if (
                have_cross_run
                and str(self.config.device).startswith("cuda")
                and torch.cuda.is_available()
            ):
                # Cross-run pairs only need IoU; same-run pairs are skipped
                # later anyway, but precomputing all is cheaper than branching.
                masks_np = np.stack([c.mask for c in candidates]).astype(
                    np.float32, copy=False
                )
                K, H, W = masks_np.shape
                with torch.autocast(device_type="cuda", enabled=False):
                    t = (
                        torch.from_numpy(masks_np)
                        .cuda(non_blocking=True)
                        .view(K, H * W)
                    )
                    area = t.sum(dim=1)
                    inter = t @ t.t()
                    union = area[:, None] + area[None, :] - inter
                    iou_matrix = (inter / union.clamp(min=1.0)).cpu().numpy()
        except Exception:
            iou_matrix = None

        # 1) Assign provisional global IDs by local (run_id, obj_id)
        #    Archived tracks do NOT participate in matching (spec §5):
        #    if the old gid maps to an archived track, allocate a fresh gid.
        candidate_gids: list[int] = []
        keys: list[RunKey] = []
        for cand in candidates:
            key = (cand.run_id, cand.local_obj_id)
            keys.append(key)
            gid = self._local_to_global.get(key)
            if gid is not None:
                track = self._tracks.get(gid)
                if track is not None and track.status == "archived":
                    gid = None  # force new allocation
            if gid is None:
                gid = self._allocate_global_id()
                self._local_to_global[key] = gid
            candidate_gids.append(gid)

        # 2) Cross-run fusion with score-desc greedy order
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(keep: int, drop: int) -> int:
            rk = find(keep)
            rd = find(drop)
            if rk != rd:
                parent[rd] = rk
            return rk

        for gid in candidate_gids:
            parent.setdefault(gid, gid)

        order = sorted(
            range(len(candidates)), key=lambda i: candidates[i].score, reverse=True
        )
        for i_pos, i in enumerate(order):
            ci = candidates[i]
            gi = find(candidate_gids[i])
            # Skip if this track is archived (should not participate in merging)
            ti = self._tracks.get(gi)
            if ti is not None and ti.status == "archived":
                continue
            for j in order[i_pos + 1 :]:
                cj = candidates[j]
                if ci.run_id == cj.run_id:
                    continue
                gj = find(candidate_gids[j])
                if gi == gj:
                    continue
                # Skip if target track is archived
                tj = self._tracks.get(gj)
                if tj is not None and tj.status == "archived":
                    continue

                # Fast bbox overlap check — skip expensive mask IoU if bboxes
                # don't overlap (IoU must be 0).
                ri_min, ci_min, ri_max, ci_max = ci.bbox
                rj_min, cj_min, rj_max, cj_max = cj.bbox
                if (
                    ri_max < rj_min
                    or rj_max < ri_min
                    or ci_max < cj_min
                    or cj_max < ci_min
                ):
                    continue

                if iou_matrix is not None:
                    iou = float(iou_matrix[i, j])
                else:
                    iou = self._mask_iou(ci.mask, cj.mask)
                if iou <= self.config.fusion.cross_run_iou_thresh:
                    continue

                cdist = float(np.linalg.norm(ci.centroid_xyz - cj.centroid_xyz))
                if depth_is_metric:
                    if cdist >= self.config.fusion.merge_centroid_dist_m:
                        continue
                else:
                    # Relative depth: normalise distance by mean Z (depth) of the
                    # two centroids so the gate is scale-invariant.
                    mean_z = (
                        abs(float(ci.centroid_xyz[2])) + abs(float(cj.centroid_xyz[2]))
                    ) / 2
                    if (
                        mean_z < 1e-6
                        or (cdist / mean_z)
                        >= self.config.fusion.merge_centroid_dist_rel
                    ):
                        continue

                li = (
                    self._tracks[gi].last_seen_t
                    if gi in self._tracks and self._tracks[gi].last_seen_t is not None
                    else frame_idx
                )
                lj = (
                    self._tracks[gj].last_seen_t
                    if gj in self._tracks and self._tracks[gj].last_seen_t is not None
                    else frame_idx
                )
                if abs(li - lj) > self.config.fusion.merge_temporal_gap:
                    continue

                gi = union(gi, gj)

        # 3) Merge historical track states for merged global IDs
        for gid in sorted(set(candidate_gids)):
            root = find(gid)
            if gid != root:
                self._merge_track_states(root, gid)

        # Keep mapping consistent globally
        for key, gid in list(self._local_to_global.items()):
            self._local_to_global[key] = find(gid)

        # 4) Keep only highest-score candidate per fused global ID for this frame
        best_idx_for_gid: dict[int, int] = {}
        for idx, cand in enumerate(candidates):
            gid = find(candidate_gids[idx])
            best_idx = best_idx_for_gid.get(gid)
            if best_idx is None or cand.score > candidates[best_idx].score:
                best_idx_for_gid[gid] = idx

        winners: dict[int, _Candidate] = {}
        for gid, idx in best_idx_for_gid.items():
            winners[gid] = candidates[idx]

        # Update current local ID mapping to winning global IDs.
        for idx, key in enumerate(keys):
            self._local_to_global[key] = find(candidate_gids[idx])

        return winners

    def _merge_track_states(self, keep_gid: int, drop_gid: int) -> None:
        if keep_gid == drop_gid:
            return

        keep = self._tracks.get(keep_gid)
        drop = self._tracks.get(drop_gid)
        if drop is None:
            return

        if keep is None:
            keep = _TrackState(track_id=keep_gid)
            self._tracks[keep_gid] = keep

        # Merge and deduplicate observations: one per frame_idx.
        # Prefer keep's observation (higher-score winner) over drop's.
        obs_by_frame: dict[int, _FrameObservation] = {}
        for obs in drop.observations:
            obs_by_frame[obs.frame_idx] = obs
        for obs in keep.observations:
            prior = obs_by_frame.get(obs.frame_idx)
            if prior is None or obs.score >= prior.score:
                obs_by_frame[obs.frame_idx] = obs
        keep.observations = sorted(obs_by_frame.values(), key=lambda x: x.frame_idx)

        if keep.last_seen_t is None or (
            drop.last_seen_t is not None and drop.last_seen_t > keep.last_seen_t
        ):
            keep.last_seen_t = drop.last_seen_t
            keep.last_centroid = drop.last_centroid

        status_rank = {"active": 0, "lost": 1, "archived": 2}
        keep.status = min(
            (keep.status, drop.status), key=lambda s: status_rank.get(s, 99)
        )
        keep.missing_streak = min(keep.missing_streak, drop.missing_streak)

        del self._tracks[drop_gid]

    def _backproject_mask_points(
        self,
        mask: np.ndarray,
        depth_t: np.ndarray,
        K_inv: np.ndarray,
        T_cw_t: np.ndarray,
        depth_conf_t: np.ndarray | None,
        frame_depth_ok: np.ndarray | None = None,
        bounds: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        """Backproject masked depth pixels to 3D world coordinates.

        Args:
            K_inv: Pre-computed inverse intrinsics (3,3) float64.
                   Computed once per frame by the caller.
            bounds: Inclusive mask bounds (row_min, col_min, row_max, col_max).
            frame_depth_ok: D7 optimization — pre-computed per-frame validity
                mask ``(depth_finite & depth_positive & conf >= thresh)``.
                When provided, we skip the redundant 3-way numpy reduction
                across the full HxW image for each mask.  ``None`` falls back
                to per-mask computation (backward compatible).
        """
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2D, got shape {mask.shape}")
        if depth_t.ndim != 2:
            raise ValueError(f"depth_t must be 2D, got shape {depth_t.shape}")
        if mask.shape != depth_t.shape:
            raise ValueError(
                f"mask/depth shape mismatch: mask={mask.shape}, depth={depth_t.shape}"
            )

        if frame_depth_ok is not None:
            if bounds is None:
                v, u = np.nonzero(mask)
            else:
                top, left, bottom, right = bounds
                v, u = np.nonzero(mask[top : bottom + 1, left : right + 1])
                # K and the depth map use full-frame pixel coordinates.
                v += top
                u += left
            if v.size == 0:
                return np.zeros((0, 3), dtype=np.float32)
            ok = frame_depth_ok[v, u]
            if not ok.all():
                v = v[ok]
                u = u[ok]
                if v.size == 0:
                    return np.zeros((0, 3), dtype=np.float32)
            d = depth_t[v, u].astype(np.float64)
        else:
            # Slow path: original logic (HxW scan per mask)
            if depth_conf_t is None:
                depth_conf_t = np.ones_like(depth_t, dtype=np.float32)
            elif depth_conf_t.shape != depth_t.shape:
                raise ValueError(
                    f"depth_conf_t shape mismatch: conf={depth_conf_t.shape}, depth={depth_t.shape}"
                )
            valid = mask & np.isfinite(depth_t) & (depth_t > 0.0)
            valid &= depth_conf_t >= self.config.depth_filter.conf_thresh
            v, u = np.nonzero(valid)
            if u.size == 0:
                return np.zeros((0, 3), dtype=np.float32)
            d = depth_t[v, u].astype(np.float64)
        uv1 = np.stack(
            [u.astype(np.float64), v.astype(np.float64), np.ones_like(d)], axis=0
        )

        rays = K_inv @ uv1
        p_cam = rays * d  # (3, N)

        p_cam_h = np.vstack([p_cam, np.ones((1, p_cam.shape[1]), dtype=np.float64)])
        p_world_h = T_cw_t.astype(np.float64) @ p_cam_h
        # Cast to float32 for storage/serialization (spec §5.5)
        return p_world_h[:3, :].T.astype(np.float32)

    def _allocate_global_id(self) -> int:
        gid = self._next_global_id
        self._next_global_id += 1
        return gid

    @staticmethod
    def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = np.logical_and(a, b).sum()
        if inter == 0:
            return 0.0
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        return float(inter / union)
