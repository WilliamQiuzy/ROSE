<h1 align="center">ROSE</h1>

<p align="center">
  <strong>Real-Time Open-World Scene Understanding from Monocular Video<br>
  via Compact Multimodal 4D Scene Graphs</strong>
</p>

<p align="center">
  Ziyue Qiu &nbsp;·&nbsp; Yong Wang &nbsp;·&nbsp; Jin Pan
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37362-5_28">Paper · ECCV 2026</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#scene-graphs">Scene graphs</a> ·
  <a href="#video-questions">Video QA</a> ·
  <a href="#image-questions">Image QA</a> ·
  <a href="docs/prompts.md">Prompts</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Licenses</a>
</p>

<p align="center">
  <a href="demos/architecture.mp4"><img src="demos/architecture.webp" width="800" alt="A kitchen video becomes a 3D scene graph. An amber 2D box follows the person walking behind the dog."></a>
  <br>
  <a href="demos/architecture.mp4"><strong>From video to a 4D scene graph</strong></a> · 13.5 s · 1080p MP4
</p>

ROSE builds a scene graph from RGB frames. Each 3D node has an appearance crop, a metric extent and a time series of 3D centroids. Edges record relative directions and distances when both objects have depth support. A separate 2D track can preserve a visible object through gaps in depth. You can inspect the graph directly or use it to answer spatial questions with Qwen2.5-VL-32B-Instruct.

This repository contains a training-free implementation of the paper and its question-answering extensions. The extensions include query-dependent object matching, camera-motion checks and spatial grounding for single images.

## Demos

<p align="center">
  <a href="demos/README.md"><img src="demos/preview.webp" width="800" alt="Four motorcycle racers form a six-edge graph. A moving camera follows three fish, a skater and a flamingo."></a>
</p>

<p align="center">
  <a href="demos/scene-graph.mp4"><strong>Tracking through a turn</strong></a> · 12 s &nbsp; | &nbsp;
  <a href="demos/relative-motion.mp4"><strong>Relative motion</strong></a> · 9 s &nbsp; | &nbsp;
  <a href="demos/motion-qa.mp4"><strong>Motion QA</strong></a> · 12 s
  <br>
  <sub>1080p MP4 · VLM4D · Real third-person footage · <a href="demos/README.md">How the demos were made</a></sub>
</p>

## Setup

Full inference targets Linux x86-64, one visible NVIDIA H200, Python 3.12 with `venv` and a driver compatible with CUDA 12.8. The runtime uses PyTorch 2.8.0 with the C++11 ABI and a Hopper build of FlashAttention 3. The full checkpoint set alone occupies 79.6 GB. Allow at least 110 GB of free disk space for installation, plus space for graphs, crops and other outputs. CPU machines can [prepare datasets and score predictions](#benchmarks).

Request access to [SAM 3.1](https://huggingface.co/facebook/sam3.1). Review the [third-party terms](THIRD_PARTY_NOTICES.md) and the dataset terms before downloading. On a minimal Debian or Ubuntu host, install the compiler and OpenCV runtime libraries as root. If using a distribution build of Python, install its matching development headers and `venv` package as well.

```bash
apt-get update
apt-get install -y --no-install-recommends ca-certificates git build-essential libgl1 libglib2.0-0 libgomp1
```

Run all subsequent commands from the checkout root. The bundled perception modules and their assets require the source checkout.

```bash
git clone https://github.com/WilliamQiuzy/ROSE.git
cd ROSE
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints-linux.txt -e '.[benchmarks]'
python -m pip check
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/third_party:$PWD/.deps/fa3${PYTHONPATH:+:$PYTHONPATH}"
python -c "import cv2, sam3.model_builder, sam3.model.sam3_multiplex_base, depth_anything_3.api, rose.qa.pipeline"
python tools/prepare_fa3.py --directory .deps/fa3
rose --help
```

Repeat the activation and both exports when starting a new shell. The attention installer verifies the extension files and exercises three FP8 head widths. Authenticate with a Hugging Face account approved for SAM 3.1, then download and verify the checkpoints.

```bash
hf auth login
python tools/prepare_models.py
python tools/prepare_models.py --verify-only
```

Add `--graph-only` to both model commands to omit Grounding DINO and Qwen. [The manifest](tools/checkpoints.json) lists each file, source and SHA-256 digest. Checkpoints remain in `models/`. The optional `export` extra installs reconstruction exporters for direct use of the bundled Depth Anything API.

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
| `image_tracks[].samples` | Sampled frame, time, normalized `xyxy` box, source and tracker score when available |
| `image_tracks[].object_id` | Reference to a retained 3D node, or `null` for an image-only history |

Coordinates use the first camera frame with X right, Y down and Z forward. An edge contains only simultaneous observations. Coincident centroids have zero distance and a null direction. A missing observation carries no motion estimate.

### When depth drops out

The optional `image_tracks` field stores 2D histories for masks that fall below the minimum number of usable depth points. Each history has its own `image_id` and `visual_anchor`. A history can overlap a 3D track in time. Use `object_id` to join them and `F_k` for metric measurements. Image-only histories never generate metric edges or enter the QA reader's 3D motion calculations.

The extension requires continuous mask support between at least two tracker frames. Boxes use the original image axes, with an exclusive right and bottom boundary. The `source` field distinguishes direct `tracker` observations from `flow`, local `appearance` matches and `interpolated` boxes. Only direct observations carry a score. No box is extrapolated beyond the last tracker frame. A track may represent part of an object or background. The tracker assigns no semantic class.

The default limit is eight auxiliary histories per clip. Set `config.fusion.max_image_tracks = 0` before constructing the runner to disable collection. The per-clip report lists `image_tracks` and the unlinked subset `image_only` separately from the metric counts. Earlier graphs may omit the extension.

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

See [Qwen2.5-VL prompts](docs/prompts.md) for the bicycle example and how the reader uses motion measurements.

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

## Benchmarks

The full installation above includes the benchmark dependencies. For dataset preparation and scoring alone, use a separate Python 3.12 environment in the checkout and install the following packages. These steps need no GPU or model weights.

```bash
python3.12 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install numpy==1.26.4 pyarrow==17.0.0 huggingface_hub==0.36.2 pillow==13.0.0
```

Download the pinned [VLM4D](https://huggingface.co/datasets/shijiezhou/VLM4D/tree/9562dc8608cf9715f979ed0c6a5409a11b3978ca) and [RoboSpatial-Home](https://huggingface.co/datasets/chanhee-luke/RoboSpatial-Home/tree/733e282c5313886106f96251c95b1b5dfc1654b8) releases. Later RoboSpatial revisions changed some questions and labels. The preparer checks the source files and video digests. Add `--local-only` to reuse complete downloads offline.

```bash
python tools/benchmark.py prepare vlm4d
python tools/benchmark.py prepare robospatial
```

Each directory under `data/` contains `clips.json` for graph construction, `questions.json` for inference and `example.json` for the first clip or image. The two question files omit answers and scoring masks. VLM4D has 1,816 questions over 1,000 video paths. RoboSpatial has 350 questions over 42 byte-distinct images. The original directory names and clip order determine video routing and batching.

### First run

On the H200, activate the full environment and repeat the two exports from [Setup](#setup). Start with one real video and one image. These examples exercise the same readers as the complete runs and cannot be scored as full benchmarks.

```bash
rose video --questions data/vlm4d/example.json --media data/vlm4d --out outputs/example-video
rose static --questions data/robospatial/example.json --media data/robospatial --out outputs/example-image
```

### Full evaluation

Use new output directories. Each command builds its own graphs. Only the scorer reads the reference answers or masks. It rejects missing, duplicate and unexpected IDs. Keep the generated `queries.json` beside the predictions so the scorer also checks the exact input manifest. The optional `--details` file records each prediction, group and correctness flag.

```bash
rose video --questions data/vlm4d/questions.json --media data/vlm4d --out outputs/vlm4d
python tools/benchmark.py score vlm4d --predictions outputs/vlm4d/predictions.json --details outputs/vlm4d/grades.json

rose static --questions data/robospatial/questions.json --media data/robospatial --out outputs/robospatial
python tools/benchmark.py score robospatial --predictions outputs/robospatial/predictions.json --details outputs/robospatial/grades.json
```

VLM4D accepts all option letters matching a repeated answer. RoboSpatial scores the yes/no prefix or checks whether either of the first two normalized points lands inside the reference mask. Overall accuracy counts questions equally.

| Dataset | Development reference | By group |
| --- | ---: | --- |
| VLM4D | 1,310/1,816 (72.14%) | Third-person 627/922, first-person 297/449, synthetic direction 346/400, synthetic false positives 40/45 |
| RoboSpatial-Home | 264/350 (75.43%) | Configuration 106/123, compatibility 76/105, context 82/122 |

These figures come from rescoring saved Qwen2.5-VL-32B development outputs with the pinned data. Both benchmarks informed the routing rules. Context answers include geometric point projection. The figures describe those development runs only. A fresh end-to-end run of this release still needs validation. Report the Git commit, GPU, `timing.json` and newly measured scores with any reproduction.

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
| [demos](demos/README.md) | Short videos, source clip IDs and example predictions |
| [tools](tools) | Checkpoint setup, attention extension installation and benchmark evaluation |
| [third_party](third_party) | Inference dependencies with their upstream licenses |

## Citation and licensing

Ziyue Qiu, Yong Wang and Jin Pan. [ROSE: Real-Time Open-World Scene Understanding from Monocular Video via Compact Multimodal 4D Scene Graphs](https://doi.org/10.1007/978-3-032-37362-5_28). ECCV 2026, LNCS 17049, pp. 521–539.

The [MIT License](LICENSE) covers original ROSE code and documentation. The bundled SAM and Depth Anything modules, model weights and external packages have separate terms. Review the [license notices](THIRD_PARTY_NOTICES.md) before use or redistribution.
