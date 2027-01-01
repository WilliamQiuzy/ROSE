"""Temporal bounds for STEP observations and tracks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalToken:
    """First and last observation times in seconds, equal for a single frame."""

    t_start: float
    t_end: float
