"""Staged video-to-VISTA execution. One tracker owner and optionally one extra decoded clip."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rose.vision.perception.cuda_graph_module import CUDAGraphedModule
from rose.vision.perception.vista_tracking import track_cpu, track_multiplex

from .model_pool import WarmModelPool
from .rose_pipeline import _get_reid_embedder
from .vista import VistaGraph


def confidence_from_expp1(values, scale=1.0):
    """Recover sigmoid(logit) from DA3's 1+exp(logit), optionally recentered."""
    valid = np.isfinite(values) & (values > 1)
    signal = np.subtract(values, 1.0, dtype=np.float32)
    return np.divide(signal, signal + scale, out=np.zeros_like(signal), where=valid)


def confidence_scale(depths):
    """Clip-level rescaling for weak signals. Ignore sky and invalid values."""
    sample = np.concatenate([d.depth_conf[::8, ::8].ravel() for d in depths])
    signal = sample[np.isfinite(sample) & (sample > 1)] - 1.0
    return min(1.0, float(np.median(signal))) if signal.size else 1.0


@torch.library.custom_op("rose::decoder_sdpa", mutates_args=())
def decoder_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Keep SDPA opaque to the compiler in SAM's short, inference-only heads."""
    if q.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v
            ).contiguous()
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).contiguous()


@decoder_sdpa.register_fake
def _fake_decoder_sdpa(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def configure_tracker(model, config, *, accelerated, graph_slots=16):
    """Apply settings to the inner tracker, not its attribute proxy."""
    inner = model.tracker.model
    if inner.num_maskmem != config.num_maskmem:
        raise ValueError(
            "SAM3 memory size must match the checkpoint's temporal embeddings"
        )
    inner.memory_temporal_stride_for_eval = config.memory_temporal_stride
    inner.use_memory_selection = False
    model._rose_skip_b6_redetect = True
    encoder = inner.transformer.encoder
    decoder = inner.sam_mask_decoder.transformer
    # The builder also enables FA3 in short-sequence heads. Restrict FP8 to
    # the two long-sequence subtrees and leave the short attention on SDPA.
    for module in model.modules():
        if hasattr(module, "use_fa3"):
            module.use_fa3 = False
    if not accelerated:
        return None
    for subtree in (model.detector.backbone.vision_backbone, encoder):
        count = 0
        for module in subtree.modules():
            if hasattr(module, "use_fa3"):
                module.use_fa3 = True
                count += 1
        if count == 0:
            raise RuntimeError("Expected SAM3 FA3 modules missing")
    for module in decoder.modules():
        if hasattr(module, "use_fa3"):
            module._rose_sdpa = decoder_sdpa
    decoder.forward = torch.compile(decoder.forward, dynamic=True, mode="default")
    encoder.forward = CUDAGraphedModule(
        encoder, name="vista_memory", max_graphs=graph_slots
    )
    return encoder.forward


class VistaRunner:
    """Use 'paper' for Hopper, 'eager' for CUDA reference, 'cpu' for diagnostics."""

    def __init__(
        self,
        config,
        backend="paper",
        *,
        adaptive_confidence=False,
        selection="length",
        rediscover=False,
        graph_slots=16,
        stream_fastsam=False,
        relative_area=False,
        recover_large=False,
        recover_seeds=False,
        save_masked=False,
    ):
        if backend not in ("paper", "eager", "cpu"):
            raise ValueError(backend)
        self.config = config
        self.backend = backend
        self.adaptive_confidence = adaptive_confidence
        self.rediscover = rediscover
        self.relative_area = relative_area
        self.recover_large = recover_large
        self.recover_seeds = recover_seeds
        self.save_masked = save_masked
        if selection not in ("length", "coverage"):
            raise ValueError(f"Unknown track selection policy {selection!r}")
        self.selection = selection
        self.cuda = backend != "cpu"
        if self.cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for full video tracking.")
        if backend == "paper":
            if torch.cuda.get_device_capability() != (9, 0):
                raise RuntimeError("The paper profile requires Hopper")
            from flash_attn_interface import flash_attn_func  # noqa: F401
        if config.sam3.sam3_propagate_stride < 1:
            raise ValueError("Propagation stride must be positive")
        config.sam3.use_multiplex = True
        config.sam3.use_memory_selection = False
        config.sam3.use_fa3 = config.sam3.enable_fa3 = backend == "paper"
        config.sam3.enable_compile = False  # selective compile below
        config.sam3.cuda_graph_memory_encoder = backend == "paper"
        config.sam3.compile_mask_decoder_transformer = backend == "paper"
        config.sam3.compile_memory_encoder = False
        if not self.cuda:
            config.da3.device = config.fastsam.device = config.device = "cpu"
            config.fusion.reid_merge = False
        self.reid_checkpoint = (
            Path(config.da3.model_path).parent / "dinov2/model.safetensors"
        )
        self.pool = WarmModelPool(config)
        self.encoder = None
        self._lifting = None
        self.pool._fastsam.stream_local = stream_fastsam
        self.pool._fastsam.load()
        self.pool._da3.load()
        if self.cuda:
            if config.fusion.reid_merge:
                _get_reid_embedder(config.fusion.reid_model, self.reid_checkpoint)
            self.pool._sam3.load()
            # The SAM builder enables exhaustive cuDNN search. DA3
            # changes shape across clips, so autotuning can allocate over
            # 100 GiB of scratch space while the tracker is running.
            torch.backends.cudnn.benchmark = False
            # The vendored predictor enters autocast in its constructor.
            # Scope it to SAM calls so FastSAM and DINO retain their own dtype.
            self.pool._sam3._predictor.bf16_context.__exit__(None, None, None)
            self.encoder = configure_tracker(
                self.pool._sam3._predictor.model,
                config.sam3,
                accelerated=backend == "paper",
                graph_slots=graph_slots,
            )
            self.depth_stream = torch.cuda.Stream()
            self.depth_stream.wait_stream(torch.cuda.current_stream())
            self.fusion_stream = torch.cuda.Stream()

    def _depth(self, frames):
        start = perf_counter()
        if self.cuda:
            # DA3 runs on another host thread. Its one-use weights need no
            # autocast cache, whose mutex can otherwise block SAM compilation.
            with (
                torch.cuda.stream(self.depth_stream),
                torch.autocast("cuda", enabled=False, cache_enabled=False),
            ):
                # DA3.forward enters its own BF16 scope and inherits the
                # disabled cache without changing its arithmetic.
                results = self.pool._da3.infer_batch(frames)
            self.depth_stream.synchronize()
        else:
            results = self.pool._da3.infer_batch(frames)
        scale = 1.0
        if self.config.da3.require_metric:
            if self.adaptive_confidence:
                scale = confidence_scale(results)
            for result in results:
                result.depth_conf = confidence_from_expp1(result.depth_conf, scale)
        return results, perf_counter() - start, scale

    def _decode(self, video):
        start = perf_counter()
        still = video.suffix.lower() in (".jpg", ".jpeg", ".png")
        if still:
            from PIL import Image

            with Image.open(video) as image:
                frames, source, times = [np.asarray(image.convert("RGB"))], [0], [0.0]
        else:
            frames, tmp, source, _, times = self.pool._extract_frames(video)
            tmp.rmdir()  # warm extractor skips JPEG writes
        if not frames:
            raise ValueError(f"No frames decoded from {video}")
        stats = {
            "video": str(video),
            "still_image": still,
            "frames": len(frames),
            "extract_s": perf_counter() - start,
        }
        return start, frames, source, times, stats

    def _perceive(self, video, depth_worker, *, decoded=None):
        start, frames, source, times, stats = (
            self._decode(video) if decoded is None else decoded
        )
        still = stats["still_image"]
        stats["decode_queue_s"] = max(0.0, perf_counter() - start - stats["extract_s"])
        keys = list(range(0, len(frames), self.config.sam3.sam3_propagate_stride))
        selected = [frames[i] for i in keys]
        depth_future = depth_worker.submit(self._depth, frames) if self.cuda else None
        if self.encoder is not None and not still:

            def wait_for_workers():
                depth_future.result()
                if self._lifting is not None:
                    self._lifting.result()

            self.encoder.before_capture = wait_for_workers
        t = perf_counter()
        if self.cuda and not still:
            try:
                with (
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    sparse = track_multiplex(
                        self.pool,
                        selected,
                        stats,
                        rediscover=self.rediscover,
                        relative_area=self.relative_area,
                        recover_large=self.recover_large,
                        recover_seeds=self.recover_seeds,
                    )
            finally:
                if self.encoder is not None:
                    self.encoder.before_capture = None
        else:
            sparse = track_cpu(self.pool, selected, stats)
        stats["tracking_incl_fastsam_s"] = perf_counter() - t
        depths, stats["da3_s"], stats["confidence_scale"] = (
            depth_future.result() if self.cuda else self._depth(frames)
        )
        stats["perception_s"] = perf_counter() - start
        stats["keyframe_masks"] = sum(map(len, sparse.values()))
        stats["depth_conf_pass_fraction"] = float(
            np.mean(
                [
                    np.mean(d.depth_conf >= self.config.depth_filter.conf_thresh)
                    for d in depths
                ]
            )
        )
        return frames, source, times, depths, keys, sparse, stats

    def _lift(self, state, capture=None, clip_index=None):
        frames, source, times, depths, keys, sparse, stats = state
        start = perf_counter()
        masks = (
            self.pool._flow_warp_skipped(frames, keys, sparse)
            if len(keys) < len(frames)
            else sparse
        )
        stats["flow_s"] = perf_counter() - start
        if capture is not None:
            capture(clip_index, source, times, keys, depths, masks)
        start = perf_counter()
        graph = VistaGraph(self.config)
        graph.reid_checkpoint = self.reid_checkpoint
        mask_frames = keys if self.save_masked else ()
        if self.cuda:
            with torch.cuda.stream(self.fusion_stream):
                graph.lift(frames, masks, depths, times, mask_frames=mask_frames)
            self.fusion_stream.synchronize()
        else:
            graph.lift(frames, masks, depths, times, mask_frames=mask_frames)
        stats["lift_s"] = perf_counter() - start
        stats["tracks_before_filtering"] = len(graph._tracks)
        return frames, source, keys, graph, stats

    def _finish(self, pending):
        future, dest, start = pending
        frames, source, keys, builder, stats = future.result()
        t = perf_counter()
        dest.mkdir(parents=True, exist_ok=False)
        graph = builder.finish(frames, dest, set(keys), selection=self.selection)
        stats["selection"] = builder.selection_stats
        graph["metadata"].update(
            backend=self.backend,
            source_indices=source,
            depth_confidence=(
                "adaptive"
                if self.adaptive_confidence
                else "sigmoid"
                if builder.metric
                else "raw"
            ),
            rediscover=self.rediscover,
            relative_area=self.relative_area,
            recover_large=self.recover_large,
            recover_seeds=self.recover_seeds,
            confidence_scale=stats["confidence_scale"],
            propagation_frames=keys,
            depth_model=Path(self.config.da3.model_path).name,
            tracker="FastSAM-single"
            if stats["still_image"]
            else "sam3.1_multiplex"
            if self.cuda
            else "FastSAM-IoU-diagnostic",
        )
        # Use the C encoder for typical clips. Stream very large exports to
        # bound transient memory rather than building another full copy.
        with (dest / "graph.json").open("w") as file:
            if sum(len(e["samples"]) for e in graph["edges"]) <= 65536:
                file.write(json.dumps(graph, allow_nan=False, separators=(",", ":")))
            else:
                json.dump(graph, file, allow_nan=False, separators=(",", ":"))
        stats.update(
            tracks=len(graph["tracks"]),
            image_tracks=len(graph["image_tracks"]),
            image_only=sum(t["object_id"] is None for t in graph["image_tracks"]),
            edges=len(graph["edges"]),
            observations=sum(len(t["F_k"]) for t in graph["tracks"]),
            graph=str(dest / "graph.json"),
            finalize_s=perf_counter() - t,
            latency_s=perf_counter() - start,
        )
        return stats

    def run(self, videos, output, *, overlap=True, prefetch_videos=False, capture=None):
        """Throughput includes decode, CPU drain, DINO, anchor and graph writes."""
        if prefetch_videos and not overlap:
            raise ValueError("Video prefetch requires overlap")
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        before = self.encoder.stats() if self.encoder else {}
        start = perf_counter()
        rows = []
        pending = None
        with (
            ThreadPoolExecutor(1) as depth,
            ThreadPoolExecutor(1) as cpu,
            ThreadPoolExecutor(1) as decode,
        ):
            queue = list(videos)
            future = (
                decode.submit(self._decode, queue[0])
                if queue and prefetch_videos
                else None
            )
            for index, video in enumerate(queue):
                decoded = future.result() if future is not None else None
                t = decoded[0] if decoded is not None else perf_counter()
                future = (
                    decode.submit(self._decode, queue[index + 1])
                    if prefetch_videos and index + 1 < len(queue)
                    else None
                )
                self._lifting = pending[0] if pending else None
                try:
                    if decoded is None:
                        state = self._perceive(video, depth)
                    else:
                        state = self._perceive(video, depth, decoded=decoded)
                        del decoded
                finally:
                    self._lifting = None
                # Drain before enqueueing another clip to bound host memory.
                if pending is not None:
                    rows.append(self._finish(pending))
                job = (
                    cpu.submit(self._lift, state)
                    if capture is None
                    else cpu.submit(self._lift, state, capture, index)
                )
                pending = (
                    job,
                    output / f"{index:04d}-{video.stem}",
                    t,
                )
                del state
                if not overlap:
                    rows.append(self._finish(pending))
                    pending = None
            if pending is not None:
                rows.append(self._finish(pending))
        if self.cuda:
            torch.cuda.synchronize()
        wall = perf_counter() - start
        if not rows:
            raise ValueError("No videos")
        total = sum(row["frames"] for row in rows)
        profile = self.encoder.stats() if self.encoder else {}
        hz = total / wall
        return {
            "backend": self.backend,
            "hardware": torch.cuda.get_device_name() if self.cuda else "CPU",
            "wall_s": wall,
            "frames": total,
            "construction_hz": hz,
            "overlap": overlap,
            "prefetch_videos": prefetch_videos,
            "latency_p50_s": float(np.median([row["latency_s"] for row in rows])),
            "latency_p95_s": float(
                np.percentile([row["latency_s"] for row in rows], 95)
            ),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
            if self.cuda
            else None,
            "cuda_graph_delta": {k: v - before[k] for k, v in profile.items()},
            "empty_graphs": sum(row["tracks"] == 0 for row in rows),
            "clips": rows,
        }
