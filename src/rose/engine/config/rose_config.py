"""Configuration for detection, tracking, depth and graph construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SAM3Config:
    score_threshold_detection: float = 0.3
    model_path: str = "models/sam3"
    trim_past_non_cond_mem_for_eval: bool = True
    offload_state_to_cpu: bool = False
    offload_video_to_cpu: bool = False
    max_discovery_per_frame: int = 2
    max_discovery_total: int = 12
    discovery_min_mask_frac: float = 0.02
    enable_compile: bool = False
    chunk_size: int = -1
    chunk_overlap: int = 3
    retain_backbone_cache: bool = True
    num_maskmem: int = 7
    memory_temporal_stride: int = 4
    max_cond_frames_in_attn: int = -1
    keep_first_cond_frame: bool = True
    use_memory_selection: bool = True
    mf_threshold: float = 0.01
    late_discovery_mode: str = "in_session"
    parallel_lift: bool = True
    parallel_lift_workers: int = 16
    early_dedup_iom: float = 0.7
    incremental_late_prop: bool = True
    flow_warp_skipped: bool = True
    interleaved_dual_stream: bool = False
    sam3_propagate_stride: int = 3
    full_propagation_stride: int = 5
    vg_stride: int = 25
    max_init_masks: int = 20
    max_active_tracks: int = 32
    enable_fa3: bool = False
    use_fa3: bool = True
    use_cutie_propagation: bool = False
    use_multiplex: bool = True
    multiplex_model_path: str = "models/sam3.1"
    multiplex_count: int = 16
    late_match_temporal_window: int = 2
    late_match_use_dino: bool = False
    late_match_dino_thresh: float = 0.62
    gpu_late_match: bool = True
    gpu_anchor_dedup: bool = True
    skip_b4_frame0_reground: bool = True
    skip_b6_redetect: bool = True
    flow_warp_workers: int = 16
    defer_session_cleanup: bool = True
    anchor_stride: int = 4
    compile_dynamic: bool = True
    compile_memory_encoder: bool = True
    compile_tracker_strong: bool = False
    cuda_graph_memory_encoder: bool = False
    fa3_everywhere: bool = False
    compile_mask_decoder_transformer: bool = True
    use_token_pruning: bool = False
    token_prune_feat_size: int = 72
    token_prune_dilate_cells: int = 2
    cross_anchor_iou_thresh: float = 0.4
    seed_containment_iom: float = 0.7
    discovery_backward_window: int = 10


@dataclass
class DA3Config:
    device: str = "cuda"
    model_path: str = "models/da3nested-giant-large"
    process_res: int = 504
    process_res_method: str = "upper_bound_resize"
    require_metric: bool = True
    chunk_size: int = -1
    chunk_overlap: int = 5


@dataclass
class FastSAMConfig:
    device: str = "cuda"
    model_path: str = "models/fastsam/FastSAM-s.pt"
    conf_threshold: float = 0.55
    iou_threshold: float = 0.9
    imgsz: int = 640
    max_det: int = 200
    discovery_iou_thresh: float = 0.3
    max_mask_frac: float = 0.35


@dataclass
class SamplingConfig:
    target_fps: float = 10.0
    max_frames: int | None = None


@dataclass
class DepthFilterConfig:
    conf_thresh: float = 0.5
    min_points: int = 50
    max_extent: float = 30.0


@dataclass
class FusionConfig:
    cross_run_iou_thresh: float = 0.4
    merge_centroid_dist_m: float = 2.0
    merge_centroid_dist_rel: float = 0.2
    merge_temporal_gap: int = 10
    lost_patience: int = 5
    archive_patience: int = 30
    enable_post_dedup: bool = True
    dedup_crop_sim_thresh: float = 0.94
    traj_merge_dist: float = 0.1
    mask_traj_iou_thresh: float = 0.25
    reid_merge: bool = True
    reid_sim_thresh: float = 0.72
    reid_model: str = "vit_base_patch14_dinov2.lvd142m"
    reid_max_2d_jump: float = 0.25
    reid_max_gap_s: float = 0.6
    enable_seq_relink: bool = True
    seq_relink_max_gap_s: float = 0.6
    seq_relink_max_3d_jump: float = 0.2
    seq_relink_max_2d_jump: float = 0.2
    seq_relink_crop_sim: float = 0.88
    min_track_observations: int = 3
    max_track_extent: float = 15.0
    # Extra image-plane histories never compete for a metric track slot.
    max_image_tracks: int = 8
    min_image_mask_fraction: float = 0.004


@dataclass
class STEPConfig:
    grid_size: int = 16
    iou_threshold: float = 0.5
    mask_outside_pixels: bool = True
    patch_crop_size: int = 64
    temporal_window: int = 0
    max_tau_per_step: int = 0


@dataclass
class VLMConfig:
    """Object anchor geometry for the local vision-language reader."""

    object_crop_size: int = 256
    object_crop_padding: float = 0.2


@dataclass
class ROSEConfig:
    sam3: SAM3Config = field(default_factory=SAM3Config)
    da3: DA3Config = field(default_factory=DA3Config)
    fastsam: FastSAMConfig = field(default_factory=FastSAMConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    depth_filter: DepthFilterConfig = field(default_factory=DepthFilterConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    step: STEPConfig = field(default_factory=STEPConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    device: str = "cuda"
    seed: int = 42
    verbose: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
