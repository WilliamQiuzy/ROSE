# ROSE in motion

Three real-world, third-person examples with a moving camera. Open the MP4 files locally or use **Download raw file** on GitHub. All three are silent 1080p edits.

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

The edits use slow motion, frame interpolation and selected tracks. FastSAM masks and optical flow help position the on-screen markers between observations. The tails show recent image motion, with background motion compensation in the aquarium and flamingo shots. The edits leave the stored graph measurements and answers unchanged. See the [benchmarks](../README.md#benchmarks) for the full evaluation.

Footage comes from the [VLM4D real video split](https://huggingface.co/datasets/shijiezhou/VLM4D/tree/9562dc8608cf9715f979ed0c6a5409a11b3978ca). The source media retain their own terms and fall outside the MIT license for the ROSE code. See [third-party notices](../THIRD_PARTY_NOTICES.md).
