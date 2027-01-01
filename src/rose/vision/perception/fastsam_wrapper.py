"""FastSAM wrapper for ROSE pipeline.

Provides class-agnostic instance segmentation via FastSAM.
Each detection includes a binary mask and a normalized bounding box
suitable for SAM3 bbox prompts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rose.engine.config.rose_config import FastSAMConfig

logger = logging.getLogger(__name__)


@dataclass
class FastSAMDetection:
    """Single FastSAM detection with mask and normalized bbox."""

    mask: np.ndarray  # (H, W) bool, full resolution
    bbox_xywh_norm: tuple[float, float, float, float]  # [xmin, ymin, w, h] in [0,1]
    score: float
    instance_idx: int


class FastSAMWrapper:
    """Wrapper around FastSAM for class-agnostic instance segmentation."""

    def __init__(self, config: FastSAMConfig | None = None):
        self.config = config or FastSAMConfig()
        self._model = None
        self.stream_local = False

    def load(self) -> None:
        """Load the FastSAM model. Called lazily on first inference."""
        if self._model is not None:
            return

        from ultralytics import FastSAM

        model_path = str(Path(self.config.model_path).resolve())
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"FastSAM weights not found: {model_path}. "
                f"Place FastSAM-s.pt in {Path(self.config.model_path).parent}."
            )
        self._model = FastSAM(model_path)
        logger.info("FastSAM loaded from %s", model_path)

    def unload(self) -> None:
        """Release the FastSAM model from GPU memory."""
        if self._model is None:
            return
        import torch

        del self._model
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("FastSAM model unloaded from GPU")

    def detect_batch(
        self,
        rgbs: list[np.ndarray],
        *,
        large_candidates: dict[int, list[FastSAMDetection]] | None = None,
    ) -> list[list[FastSAMDetection]]:
        """Run FastSAM on a batch of RGB anchor frames."""
        self.load()
        import cv2

        if not rgbs:
            return []

        # Pre-convert to BGR; ultralytics accepts a list and batches internally.
        bgrs = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) for rgb in rgbs]

        predictor = getattr(self._model, "predictor", None)
        if self.stream_local and predictor is not None and predictor.done_warmup:
            results = _predict_unprofiled(predictor, bgrs)
        else:
            results = self._model(
                bgrs,
                device=self.config.device,
                retina_masks=True,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.imgsz,
                verbose=False,
            )

        all_dets: list[list[FastSAMDetection]] = []
        for k, rgb in enumerate(rgbs):
            h, w = rgb.shape[:2]
            res = results[k] if k < len(results) else None
            if res is None or res.masks is None or len(res.masks) == 0:
                all_dets.append([])
                continue
            masks_data = res.masks.data.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else None
            ranked = []
            for i, mask_raw in enumerate(masks_data):
                mask_full = (
                    mask_raw
                    if mask_raw.shape == (h, w)
                    else cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                )
                mask_bool = mask_full > 0.5
                area = int(np.count_nonzero(mask_bool))
                if area == 0:
                    continue
                frac = area / (h * w)
                oversized = (
                    self.config.max_mask_frac > 0 and frac > self.config.max_mask_frac
                )
                if oversized and (large_candidates is None or frac > 0.65):
                    continue
                bbox_xywh_norm = _mask_to_bbox_xywh_norm(mask_bool, w, h)
                score = float(confs[i]) if confs is not None and i < len(confs) else 1.0
                candidate = FastSAMDetection(
                    mask=mask_bool,
                    bbox_xywh_norm=bbox_xywh_norm,
                    score=score,
                    instance_idx=i,
                )
                if oversized:
                    # An opt-in side channel keeps the normal ranking and max_det intact.
                    large_candidates.setdefault(k, []).append(candidate)
                else:
                    ranked.append((area, candidate))
            ranked.sort(key=lambda item: item[0], reverse=True)
            if self.config.max_det > 0:
                ranked = ranked[: self.config.max_det]
            all_dets.append([det for _, det in ranked])
        return all_dets

    def detect(self, rgb: np.ndarray) -> list[FastSAMDetection]:
        """Run FastSAM on a single RGB image.

        Args:
            rgb: RGB image as (H, W, 3) uint8 ndarray.

        Returns:
            List of FastSAMDetection sorted by mask area descending.
        """
        self.load()
        import cv2

        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        results = self._model(
            bgr,
            device=self.config.device,
            retina_masks=True,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            verbose=False,
        )

        if not results or results[0].masks is None or len(results[0].masks) == 0:
            return []

        masks_data = results[0].masks.data.cpu().numpy()  # (N, H', W')
        confs = (
            results[0].boxes.conf.cpu().numpy()
            if results[0].boxes is not None
            else None
        )

        detections: list[FastSAMDetection] = []
        for i, mask_raw in enumerate(masks_data):
            # Resize mask to full frame resolution
            mask_full = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_bool = mask_full > 0.5

            area = int(mask_bool.sum())
            if area == 0:
                continue

            # Skip masks that are too large (likely background)
            frac = area / (h * w)
            if self.config.max_mask_frac > 0 and frac > self.config.max_mask_frac:
                continue

            # Extract normalized bbox from mask
            bbox_xywh_norm = _mask_to_bbox_xywh_norm(mask_bool, w, h)
            score = float(confs[i]) if confs is not None and i < len(confs) else 1.0

            detections.append(
                FastSAMDetection(
                    mask=mask_bool,
                    bbox_xywh_norm=bbox_xywh_norm,
                    score=score,
                    instance_idx=i,
                )
            )

        # Sort by mask area descending
        detections.sort(key=lambda d: d.mask.sum(), reverse=True)

        # Limit by max_det
        if self.config.max_det > 0:
            detections = detections[: self.config.max_det]

        return detections


def _mask_to_bbox_xywh_norm(
    mask: np.ndarray, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Convert a boolean mask to normalized [xmin, ymin, w, h] in [0, 1]."""
    if mask.dtype == np.bool_:
        import cv2

        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        return (x / img_w, y / img_h, w / img_w, h / img_h)
    ys, xs = np.where(mask)
    xmin = float(xs.min()) / img_w
    ymin = float(ys.min()) / img_h
    bw = float(xs.max() - xs.min() + 1) / img_w
    bh = float(ys.max() - ys.min() + 1) / img_h
    return (xmin, ymin, bw, bh)


def _predict_unprofiled(predictor, images):
    """Reuse an initialized FastSAM predictor without device-wide timing fences.

    For VISTA's single-owner, fixed-configuration predictor only. The public
    call initializes the model and warms it on the first batch. Keep the same
    source loader and pre/postprocessing, including retina mask restoration.
    """
    import torch

    with predictor._lock, torch.inference_mode():
        predictor.setup_source(images)
        results = []
        try:
            for batch in predictor.dataset:
                predictor.batch = batch
                original = batch[1]
                inputs = predictor.preprocess(original)
                outputs = predictor.inference(inputs)
                results.extend(predictor.postprocess(outputs, inputs, original))
        finally:
            predictor.batch = None
        if len(results) != len(images):
            raise RuntimeError("FastSAM result count mismatch")
        return results
