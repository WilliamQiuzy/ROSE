# ROSE

**Real-Time Open-World Scene Understanding from Monocular Video via Compact Multimodal 4D Scene Graphs**

[Paper · ECCV 2026](https://doi.org/10.1007/978-3-032-37362-5_28) · [Setup](#setup) · [Scene graphs](#scene-graphs) · [Video questions](#video-questions) · [Image questions](#image-questions) · [Licenses](THIRD_PARTY_NOTICES.md)

ROSE builds a scene graph from RGB frames. Each object has an appearance crop, a metric extent and a time series of 3D centroids. Edges record relative directions and distances while both objects are visible. You can inspect the graph directly or use it to answer spatial questions with Qwen2.5-VL-32B-Instruct.

This repository contains a training-free implementation of the paper and its question-answering extensions. The extensions include query-dependent object matching, camera-motion checks and spatial grounding for single images.

## Setup

The target system is Linux x86-64 with one visible NVIDIA H200, Python 3.12, PyTorch 2.8.0 with CUDA 12.8 and a compatible NVIDIA driver. The attention extension requires the C++11 ABI. Install from the source checkout so the bundled perception modules and their assets are available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
export CUDA_VISIBLE_DEVICES=0
python tools/prepare_fa3.py --directory .deps/fa3
export PYTHONPATH="$PWD/third_party:$PWD/.deps/fa3${PYTHONPATH:+:$PYTHONPATH}"
rose --help
```

Review the [third-party terms](THIRD_PARTY_NOTICES.md) and obtain access to [SAM 3.1](https://huggingface.co/facebook/sam3.1). Authenticate with the Hugging Face CLI in the same environment. The model download is large. The graph command needs only the perception checkpoints. For question answering, run the full installation below.

```bash
hf auth login
python tools/prepare_models.py
python tools/prepare_models.py --verify-only
```

Add `--graph-only` to both model commands to omit Grounding DINO and Qwen. [The manifest](tools/checkpoints.json) lists each file, source and SHA-256 digest. Checkpoints remain in `models/`. Repeat the environment activation and exports in new shells.

## Scene graphs

Create `clips.json` as a JSON array of paths relative to a media directory. The order defines the zero-based clip indices.

```json
["street.mp4", "room.jpg"]
```

```bash
rose graph --manifest clips.json --media media --out outputs/scene
```

Use a new output directory for each run. `report.json` lists per-clip paths and timings. Each clip has a `graph.json` and a `crops/` directory for its visual anchors. Retain the original media and output paths when reusing a report.

| Field | Meaning |
| --- | --- |
| `metadata.source_indices` | Original frame numbers for the sampled timeline |
| `tracks[].visual_anchor` | Crop path relative to the graph, representative frame and score |
| `tracks[].F_k` | Observed centroid `c` in metres at time `t` in seconds |
| `edges[].samples` | Rows of `[t, ux, uy, uz, distance]` from source to target |

Coordinates use the first camera frame with X right, Y down and Z forward. An edge contains only simultaneous observations. Coincident centroids have zero distance and a null direction. A missing observation carries no motion estimate.

## Video questions

Use an unlabeled JSON array in `video.json`. Questions can share a clip. ROSE computes file hashes and assigns clip indices when omitted. Use unique question IDs and four choices. Each choice may be text or an integer.

```json
[
  {
    "id": "street-1",
    "media": "street.mp4",
    "question": "Which direction is the bicycle moving in the image?",
    "choices": {"A": "left", "B": "right", "C": "stationary", "D": "no bicycle"}
  }
]
```

```bash
rose video --questions video.json --media media --out outputs/video
```

The video reader keeps all visual tokens for up to 32 uniformly sampled frames per clip. It shares the video prefix across questions. The question and available tracks determine which identity, motion and camera checks run. The reader supplies the final option letter. A clip must have at least eight sampled frames.

The VLM4D adapter recognizes `ego4d/` and `videos_synthetic/` in relative paths. Other paths use third-person video handling. Preserve these directory names when using the corresponding subsets. The default graph batch contains 64 clips. Adjust `--chunk` to change the batch size.

## Image questions

Use `configuration` for relative positions, `compatibility` for available space and `context` for point placement. The latter two use the RoboSpatial question templates shown below. Supported relations are left of, right of, behind, in front of, above and below.

```json
[
  {"id": 0, "media": "room.jpg", "split": "configuration", "question": "Is the lamp above the desk? Answer yes or no."},
  {"id": 1, "media": "room.jpg", "split": "compatibility", "question": "Can the book fit left of the lamp? Answer yes or no."},
  {"id": 2, "media": "room.jpg", "split": "context", "question": "Pinpoint several points within the vacant space situated to the left of the lamp."}
]
```

```bash
rose static --questions images.json --media media --out outputs/images
```

The command builds image graphs automatically. To reuse a previous run, pass `--report outputs/scene/report.json` and include the corresponding `clip` index in each question. For the two-item scene manifest above, `room.jpg` has index 1. The pipeline checks that the image path matches the graph. The spatial reader uses two detector views and converts pixel predictions to normalized image coordinates with the origin at the upper left.

## Results and timing

Both question commands write `predictions.json` with IDs, routes and answers, plus `timing.json` with wall time. The static output uses yes/no text or a string containing up to two normalized point pairs. Keep output directories private if the media, crops or questions are sensitive.

The graph sampler targets 10 frames per second of source video. Throughput depends on clip length, resolution, object count and question workload. `construction_hz` measures graph construction after model initialization. For video QA, `graph_hz` measures the graph batches and `wall_hz` covers the whole command from manifest preparation through the final answer file, including initialization and warm-up.

## Source layout

| Directory | Contents |
| --- | --- |
| [engine](src/rose/engine) | Sampling, scheduling, object association and metric graph construction |
| [vision](src/rose/vision) | FastSAM, SAM 3.1, depth inference and CUDA graph capture |
| [reasoning](src/rose/reasoning) | Spatial and temporal representations |
| [qa](src/rose/qa) | Grounding, motion measurements, visual tokens and answer decoding |
| [tools](tools) | Checkpoint and attention extension setup |
| [third_party](third_party) | Inference dependencies with their upstream licenses |

## Citation and licensing

Ziyue Qiu, Yong Wang and Jin Pan. [ROSE: Real-Time Open-World Scene Understanding from Monocular Video via Compact Multimodal 4D Scene Graphs](https://doi.org/10.1007/978-3-032-37362-5_28). ECCV 2026, LNCS 17049, pp. 521–539.

The [MIT License](LICENSE) covers original ROSE code and documentation. The bundled SAM and Depth Anything modules, model weights and external packages have separate terms. Review the [license notices](THIRD_PARTY_NOTICES.md) before use or redistribution.
