"""ROSE §§3.3–3.4. Lift in parallel, fuse in time order, serialize VISTA."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .image_tracks import ImageTracks, serialize, usable_misses
from .rose_pipeline import (
    FastFrameInput,
    FastLocalDetection,
    ROSEPipeline,
    _get_reid_embedder,
)


def pairwise_edges(tracks):
    """Evaluate every co-visible pair in time blocks, preserving input pair order."""
    indexed = []
    for track in tracks:
        samples = track["F_k"]
        by_time = {p["t"]: p["c"] for p in samples}
        if len(samples) != len(by_time):
            raise ValueError("Duplicate timestamp in track")
        indexed.append(by_time)
    if len(tracks) < 2:
        return []
    times = sorted(set().union(*indexed))
    if not times:
        return []
    slots = {t: i for i, t in enumerate(times)}
    centers = np.empty((len(tracks), len(times), 3), dtype=np.float64)
    visible = np.zeros(centers.shape[:2], dtype=bool)
    for i, samples in enumerate(indexed):
        if samples:
            columns = [slots[t] for t in samples]
            centers[i, columns] = list(samples.values())
            visible[i, columns] = True
    left, right = np.triu_indices(len(tracks), k=1)
    rows = [[] for _ in left]
    # Cap temporary arrays for longer videos. Never form displacements where
    # either track is absent. nonzero yields pair-major, chronological indices.
    for start in range(0, len(times), 256):
        block = visible[:, start : start + 256]
        pairs, t = np.nonzero(block[left] & block[right])
        if not pairs.size:
            continue
        t += start
        delta = centers[right[pairs], t] - centers[left[pairs], t]
        distance = np.linalg.norm(delta, axis=1)
        direction = delta / np.where(distance > 0, distance, 1)[:, None]
        for p, k, xyz, d in zip(
            pairs.tolist(), t.tolist(), direction.tolist(), distance.tolist()
        ):
            rows[p].append([times[k], *(xyz if d else [None] * 3), d])
    return [
        {
            "source": tracks[i]["object_id"],
            "target": tracks[j]["object_id"],
            "samples": samples,
        }
        for i, j, samples in zip(left, right, rows)
        if samples
    ]


def select_tracks(tracks, key_times, budget, policy):
    """Allocate K slots after geometric filtering. Leave every retained node intact."""
    if policy not in ("length", "coverage"):
        raise ValueError(f"Unknown track selection policy {policy!r}")

    def original(track):
        return (
            -len(track["F_k"]),
            -track["visual_anchor"]["score"],
            track["object_id"],
        )

    if budget <= 0 or len(tracks) <= budget:
        selected = tracks
    elif policy == "length":
        selected = sorted(tracks, key=original)[:budget]
    else:
        # Count each propagation frame once. Warped observations still appear
        # in F_k and all edges, but are weaker evidence for retaining a track.
        support = [
            tuple(p["t"] for p in track["F_k"] if p["t"] in key_times)
            for track in tracks
        ]
        coverage = dict.fromkeys(key_times, 0)

        def priority(i):
            length, score, gid = original(tracks[i])
            gain = sum(1.0 / (1 + coverage[t]) for t in support[i])
            return (-len(support[i]), length, -gain, score, gid)

        remaining = set(range(len(tracks)))
        selected = []
        for _ in range(budget):
            i = min(remaining, key=priority)
            remaining.remove(i)
            selected.append(tracks[i])
            for t in support[i]:
                coverage[t] += 1

    return sorted(selected, key=lambda track: track["object_id"])


def selection_metrics(tracks, key_times):
    """Diagnostics for object allocation. Only count co-visibility on tracking frames."""
    columns = {t: i for i, t in enumerate(sorted(key_times))}
    present = np.zeros((len(tracks), len(columns)), dtype=np.int32)
    for i, track in enumerate(tracks):
        for sample in track["F_k"]:
            if sample["t"] in columns:
                present[i, columns[sample["t"]]] = 1
    shared = (present @ present.T)[np.triu_indices(len(tracks), 1)]
    return {
        "ids": [track["object_id"] for track in tracks],
        "observations": sum(len(track["F_k"]) for track in tracks),
        "tracks_per_keyframe": present.sum(axis=0).tolist(),
        "tracks_with_two_keyframes": int((present.sum(axis=1) >= 2).sum()),
        "pairs_with_two_keyframes": int((shared >= 2).sum()),
        "mean_anchor_score": float(
            np.mean([t["visual_anchor"]["score"] for t in tracks])
        )
        if tracks
        else None,
    }


def _crop(image, box, vlm, mask=None):
    y0, x0, y1, x1 = box
    ph = int((y1 - y0 + 1) * vlm.object_crop_padding)
    pw = int((x1 - x0 + 1) * vlm.object_crop_padding)
    rows = slice(max(0, y0 - ph), y1 + 1 + ph)
    cols = slice(max(0, x0 - pw), x1 + 1 + pw)
    region = image[rows, cols]
    if mask is not None:
        region = np.where(mask[rows, cols, None], region, 0)
    return cv2.resize(region, (vlm.object_crop_size,) * 2, interpolation=cv2.INTER_AREA)


def _embed(crops, name, checkpoint=None):
    import torch

    model, mean, std = _get_reid_embedder(name, checkpoint)
    size = model.patch_embed.img_size
    batch = np.stack([cv2.resize(c, (size[1], size[0])) for c in crops])
    with torch.inference_mode():
        x = torch.from_numpy(batch).to(mean.device).permute(0, 3, 1, 2).float() / 255
        features = model((x - mean) / std)
        return torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy()


class VistaGraph(ROSEPipeline):
    """Build one clip, using the normal ROSE track lifecycle and cross-run fusion."""

    use_patch_tokens = False  # VISTA sends a single padded native image per track.
    windowed_lifting = True

    def reset(self):
        super().reset()
        self._images = ImageTracks()

    def _merge_track_states(self, keep_gid, drop_gid):
        super()._merge_track_states(keep_gid, drop_gid)
        if keep_gid != drop_gid:
            self._images.merged[drop_gid] = keep_gid

    def lift(self, frames, masks, depths, times, *, mask_frames=()):
        self.reset()
        # The winning observation retains its STEP
        # object even when tracks are merged or re-identified.
        self._anchor_masks = {}
        mask_frames = set(mask_frames)
        n = len(frames)
        if not n or len(depths) != n or len(times) != n:
            raise ValueError("Expected one depth and timestamp per sampled frame")
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        self.metric = bool(depths[0].is_metric)
        if any(bool(d.is_metric) != self.metric for d in depths):
            raise ValueError("Mixed metric and relative depth")
        if self.config.da3.require_metric and not self.metric:
            raise ValueError("The paper profile requires metric depth")
        # DA3Wrapper already normalizes T_wc. Also support replay of raw poses.
        origin = np.linalg.inv(depths[0].T_wc)
        collect = n > 1 and self.config.fusion.max_image_tracks > 0

        def project(i):
            d = depths[i]
            if frames[i].shape[:2] != d.depth.shape:
                raise ValueError("RGB and depth resolution differ")
            dets = [
                FastLocalDetection(m.run_id, m.obj_id_local, m.mask, m.score)
                for m in masks.get(i, [])
            ]
            frame = FastFrameInput(
                i,
                d.depth,
                d.K,
                d.T_wc @ origin,
                dets,
                d.depth_conf,
                self.metric,
                float(times[i]),
            )
            rejected = [] if collect else None
            result = self.compute_candidates(frame, depth_misses=rejected)
            misses = list(usable_misses(rejected, self.config)) if rejected else []
            return frame, result, misses

        workers = (
            self.config.sam3.parallel_lift_workers
            if self.config.sam3.parallel_lift
            else 1
        )
        with ThreadPoolExecutor(max_workers=max(1, min(workers, n))) as pool:
            for frame, candidates, misses in pool.map(project, range(n)):
                if frame.frame_idx in mask_frames:
                    for c in candidates[1]:
                        self._anchor_masks[frame.frame_idx, id(c.step)] = c.mask
                self.process_frame(frame, precomputed=candidates)
                if collect:
                    self._images.observe(
                        frame.frame_idx, misses, candidates[1], self._local_to_global
                    )

    def _image_tracks(self, tracks, frames, directory, keyframes):
        histories = self._images.select(self, tracks, keyframes)
        for index, node, anchor, span in histories:
            path = f"crops/image_{index:04d}.jpg"
            crop = _crop(frames[anchor.frame], anchor.box, self.config.vlm)
            if not cv2.imwrite(
                str(directory / path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"Cannot save image anchor {path}")
            yield {
                "image_id": index,
                "object_id": node,
                "visual_anchor": {
                    "path": path,
                    "frame": anchor.frame,
                    "score": anchor.score,
                },
                "samples": list(
                    serialize(span, frames, self._frame_timestamps, keyframes)
                ),
            }

    def _anchors(self, frames, keyframes):
        anchors = {}
        for gid, state in self._tracks.items():
            # A warped mask inherits the source score. It isn't a SAM observation.
            actual = [o for o in state.observations if o.frame_idx in keyframes]
            if not actual:
                continue
            score = max(o.score for o in actual)
            candidates = (
                (o, _crop(frames[o.frame_idx], o.bbox, self.config.vlm))
                for o in actual
                if o.score == score
            )
            obs, crop = max(candidates, key=lambda pair: pair[1].mean())
            masked = alpha = None
            if self._anchor_masks:
                mask = self._anchor_masks[obs.frame_idx, id(obs.step)]
                masked = _crop(frames[obs.frame_idx], obs.bbox, self.config.vlm, mask)
                # The RGB silhouette alone is ambiguous on dark pixels. Keep a
                # registered coverage plane with the identical box and resizing.
                alpha = _crop(
                    (mask != 0).astype(np.uint8) * 255, obs.bbox, self.config.vlm
                )
            anchors[gid] = (
                score,
                float(crop.mean()),
                obs.frame_idx,
                crop,
                masked,
                alpha,
            )
        self._anchor_masks.clear()
        return anchors

    def _reidentify(self, anchors):
        """Join disjoint spans by cosine similarity without merging co-visible IDs."""
        cfg = self.config.fusion
        span = {
            g: (s.observations[0].frame_idx, s.observations[-1].frame_idx)
            for g, s in self._tracks.items()
            if g in anchors
        }
        pairs = [
            (i, j)
            for i in span
            for j in span
            if 0 < span[j][0] - span[i][1] <= cfg.lost_patience + cfg.archive_patience
        ]
        if not cfg.reid_merge or not pairs:
            return
        gids = sorted({g for pair in pairs for g in pair})
        feats = dict(
            zip(
                gids,
                _embed(
                    [anchors[g][3] for g in gids],
                    cfg.reid_model,
                    getattr(self, "reid_checkpoint", None),
                ),
            )
        )
        matches = sorted(
            ((float(feats[i] @ feats[j]), i, j) for i, j in pairs), reverse=True
        )
        root = {g: g for g in gids}
        for score, i, j in matches:
            if score <= cfg.reid_sim_thresh:
                break
            a, b = root[i], root[j]
            if a == b or span[a][1] >= span[b][0]:
                continue
            self._merge_track_states(a, b)
            span[a] = (span[a][0], span[b][1])
            if anchors[b][:2] > anchors[a][:2]:
                anchors[a] = anchors[b]
            del anchors[b]
            for g in gids:
                if root[g] == b:
                    root[g] = a

    def finish(self, frames, directory: Path, keyframes, *, selection="length"):
        anchors = self._anchors(frames, keyframes)
        self._reidentify(anchors)
        (directory / "crops").mkdir(parents=True, exist_ok=True)
        candidates = []
        budget = self.config.sam3.max_active_tracks
        ranked = sorted(
            anchors,
            key=lambda g: (-len(self._tracks[g].observations), -anchors[g][0], g),
        )
        for gid in ranked:
            # Retain the original early exit for the baseline. The coverage
            # policy needs all eligible candidates before allocating slots.
            if selection == "length" and budget > 0 and len(candidates) >= budget:
                break
            score, _, idx, _, _, _ = anchors[gid]
            state = self._tracks[gid]
            obs = state.observations
            if len(obs) < min(len(frames), self.config.fusion.min_track_observations):
                continue
            extents = [
                (s.x_max - s.x_min, s.y_max - s.y_min, s.z_max - s.z_min)
                for s in (o.step.shape for o in obs)
            ]
            extent = np.median(extents, axis=0).tolist()
            if self.metric and max(extent) > self.config.fusion.max_track_extent:
                continue
            path = f"crops/obj_{gid:04d}.jpg"
            trajectory = [
                {"t": o.timestamp_s, "c": [c.x, c.y, c.z]}
                for o in obs
                for c in (o.step.centroid,)
            ]
            candidates.append(
                {
                    "object_id": gid,
                    "visual_anchor": {"path": path, "frame": idx, "score": score},
                    "extent": extent,
                    "image_position": self._center_to_position_9(obs[0].mask_center_2d),
                    "F_k": trajectory,
                }
            )
        key_times = {self._frame_timestamps[i] for i in keyframes}
        tracks = select_tracks(candidates, key_times, budget, selection)
        self.selection_stats = {selection: selection_metrics(tracks, key_times)}
        if selection == "coverage":
            # Same post-ReID candidates, no second model pass or changes to M.
            baseline = select_tracks(candidates, key_times, budget, "length")
            self.selection_stats.update(
                eligible=len(candidates), length=selection_metrics(baseline, key_times)
            )
        for track in tracks:
            crop = anchors[track["object_id"]][3]
            path = track["visual_anchor"]["path"]
            if not cv2.imwrite(
                str(directory / path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"Cannot save anchor {path}")
            masked = anchors[track["object_id"]][4]
            if masked is not None:
                masked_path = Path(path).with_suffix(".masked.jpg")
                if not cv2.imwrite(
                    str(directory / masked_path),
                    cv2.cvtColor(masked, cv2.COLOR_RGB2BGR),
                ):
                    raise OSError(f"Cannot save masked anchor {masked_path}")
                track["visual_anchor"]["masked_path"] = str(masked_path)
                mask_path = Path(path).with_suffix(".mask.png")
                if not cv2.imwrite(
                    str(directory / mask_path), anchors[track["object_id"]][5]
                ):
                    raise OSError(f"Cannot save aligned mask {mask_path}")
                track["visual_anchor"]["mask_path"] = str(mask_path)
        edges = pairwise_edges(tracks)
        images = list(self._image_tracks(tracks, frames, directory, keyframes))
        return {
            "metadata": {
                "schema": "ROSE-VISTA/1",
                "num_frames": len(frames),
                "num_tracks": len(tracks),
                "num_edges": len(edges),
                "num_image_tracks": len(images),
                "units": "m" if self.metric else "relative",
                "time_units": "s",
                "coordinate_system": "Camera 0, +X right, +Y down, +Z forward",
                "edge_samples": ["t", "ux", "uy", "uz", "distance"],
            },
            "tracks": tracks,
            "edges": edges,
            "image_tracks": images,
        }
