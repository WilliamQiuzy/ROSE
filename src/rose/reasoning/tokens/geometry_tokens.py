"""Geometry tokens for STEP encoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CentroidToken:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class ShapeToken:
    x_mu: float
    x_sigma: float
    x_min: float
    x_max: float
    y_mu: float
    y_sigma: float
    y_min: float
    y_max: float
    z_mu: float
    z_sigma: float
    z_min: float
    z_max: float


def build_centroid_token(points_xyz: np.ndarray) -> CentroidToken:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    mean = points_xyz.mean(axis=0)
    return CentroidToken(x=float(mean[0]), y=float(mean[1]), z=float(mean[2]))


def build_shape_token(
    points_xyz: np.ndarray, extent_pct: float = 2.0, sigma_k: float = 3.0
) -> ShapeToken:
    """Build a 3D shape token (per-axis mean/std/min/max) for an object.

    Depth-outlier rejection uses the per-axis mean/std ``(mu, sigma)``: points
    lying beyond ``sigma_k`` standard deviations from the mean are dropped before
    the extent is measured.  ``x_min/x_max`` etc. are then ROBUST percentile bounds
    of the surviving inliers, not raw min/max.  A few backprojected mask pixels
    land at wildly wrong depths (mask-edge bleed onto background, depth-map noise
    on far objects); with metric DA3 depth this inflated the 3D extent badly (a
    ~0.5 m gate reading 5.5 m deep).  Sigma-clipping on ``(mu, sigma)`` plus the
    [extent_pct, 100-extent_pct] percentiles trims those outliers so the extent
    reflects the object's real size.  extent_pct=2.0 → 2nd/98th percentile;
    sigma_k=3.0 → 3-sigma clip.
    """
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    mu = points_xyz.mean(axis=0)
    sigma = points_xyz.std(axis=0)
    # Sigma-clip on (mu, sigma): reject per-axis depth outliers, then bound the
    # surviving inliers.  This makes (mu, sigma) actively drive outlier rejection.
    pts = points_xyz
    if sigma_k > 0.0 and points_xyz.shape[0] >= 20:
        inlier = np.all(np.abs(points_xyz - mu) <= sigma_k * sigma + 1e-9, axis=1)
        if int(inlier.sum()) >= 3:
            pts = points_xyz[inlier]
    if extent_pct > 0.0 and pts.shape[0] >= 20:
        mins = np.percentile(pts, extent_pct, axis=0)
        maxs = np.percentile(pts, 100.0 - extent_pct, axis=0)
    else:
        # Too few points for a stable percentile → raw min/max.
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
    return ShapeToken(
        x_mu=float(mu[0]),
        x_sigma=float(sigma[0]),
        x_min=float(mins[0]),
        x_max=float(maxs[0]),
        y_mu=float(mu[1]),
        y_sigma=float(sigma[1]),
        y_min=float(mins[1]),
        y_max=float(maxs[1]),
        z_mu=float(mu[2]),
        z_sigma=float(sigma[2]),
        z_min=float(mins[2]),
        z_max=float(maxs[2]),
    )
