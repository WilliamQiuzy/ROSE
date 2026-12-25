# ROSE in motion

Four silent 1080p videos use real third-person footage from VLM4D. Open the MP4 files locally or use **Download raw file** on GitHub.

## From video to a 4D scene graph

[![The kitchen scene passes through segmentation, metric depth and a rotating 3D point cloud before the graph returns to the video.](architecture.webp)](architecture.mp4)

[Architecture · 13.5 s](architecture.mp4) follows a dog in a kitchen (YouTube-VOS · `youtube047`). The video pauses at 1.60 s. We back-project the saved metric depth using the camera intrinsics and color the points with RGB and selected masks. A virtual camera orbits the reconstruction. The overlay shows five of the seven 3D nodes and the ten edges between them.

Watch the amber **2D** bracket as playback resumes. It follows the jacket of the person walking behind the dog. The jacket had too few reliable depth points for a 3D node. Its [image track](../README.md#when-depth-drops-out) spans 1.50–2.10 s of source video, with three tracker observations, two appearance matches, one flow estimate and one interpolated box. The bracket disappears in the orbit view because the track has no measured 3D position.

## Moving-camera examples

| Clip | What to watch | VLM4D source |
| --- | --- | --- |
| [01 · Tracking through a turn](scene-graph.mp4) · 12 s | Four riders enter the turn. The picture pauses as six edges form, then the view rotates around the graph and returns to the race. | DAVIS · `motorbike-race` |
| [02 · Relative motion](relative-motion.mp4) · 9 s | Three fish move through the frame. The gold edge and distance trace follow A and C as they draw closer. | DAVIS · `gold-fish` |
| [03 · Motion QA](motion-qa.mp4) · 12 s | The camera follows a skater, then a flamingo. Watch the building and the rock move across the frame. | YouTube-VOS · `youtube050` and DAVIS · `flamingo` |

## Which way are they moving?

Both runs used Qwen2.5-VL-32B-Instruct. The captions shorten the questions and show the selected answer text from two saved examples.

| VLM4D question | Subject | Video only | ROSE | Reference |
| --- | --- | --- | --- | --- |
| `real/validation_866` | Skater | Right | Left | Left |
| `real/validation_280` | Foreground flamingo | Not moving | Right | Right |

## Reading the overlays

The rotating view projects four recorded 3D centroids at 1.50 s into the race clip. The two highlighted edges measure 3.40 m and 3.83 m. In the aquarium, A, B and C correspond to tracks 0, 1 and 2. The trace interpolates the 27 recorded A–C distances from 0.625 s through 3.208 s. These distances are model estimates.

The edits use slow motion, frame interpolation and selected tracks. The architecture clip replays archived SAM 3.1 masks and Depth Anything 3 outputs through the graph builder. FastSAM masks and optical flow help position the on-screen markers in the moving-camera examples. The tails show recent image motion, with background motion compensation in the aquarium and flamingo shots. The edits leave the stored graph measurements and answers unchanged. See the [benchmarks](../README.md#benchmarks) for the full evaluation.

Footage comes from the [VLM4D real video split](https://huggingface.co/datasets/shijiezhou/VLM4D/tree/9562dc8608cf9715f979ed0c6a5409a11b3978ca). The source media retain their own terms and fall outside the MIT license for the ROSE code. See [third-party notices](../THIRD_PARTY_NOTICES.md).
