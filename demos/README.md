# ROSE in motion

Three silent 1080p clips illustrate the same pipeline at different scales. Open the MP4 files locally or use **Download raw file** on GitHub.

| Video | What to watch | VLM4D source |
| --- | --- | --- |
| [Video to graph](scene-graph.mp4) · 13 s | A single RGB frame separates into object masks and metric depth. The camera orbits the point cloud as five tracks and their edges appear. | `synth_175` |
| [Relative motion](relative-motion.mp4) · 12 s | The gold edge joins the excavator and a dirt mound. Their estimated centroid distance falls from 13.68 m to 8.72 m. The mint trail traces the excavator's earlier positions. | `synth_120` |
| [Motion QA](motion-qa.mp4) · 14 s | Two robots, one question. The split screen replays both clips with the model's answers. | `synth_175`, `synth_065` |

## Which way is the robot moving?

Both examples use Qwen2.5-VL-32B-Instruct. The video shortens the question and shows the selected answer text because the option order differs between clips.

| VLM4D question | Video only | ROSE | Reference |
| --- | --- | --- | --- |
| `synthetic/validation_195` | Left | Left | Left |
| `synthetic/validation_73` | Left | Not moving | Not moving |

## Source and rendering

The clips use the synthetic split of [VLM4D](https://huggingface.co/datasets/shijiezhou/VLM4D/tree/9562dc8608cf9715f979ed0c6a5409a11b3978ca). The original media remain subject to the source terms and are outside the MIT license for the ROSE code. See the [third-party notices](../THIRD_PARTY_NOTICES.md).

We rendered FastSAM-s masks and back-projected Depth Anything 3 metric depth from selected frames. The overlays use saved ROSE tracks, edges and predictions. The distance display interpolates samples from edge `0–3` between 0.33 s and 4.92 s of the source clip. These are model estimates. The camera orbits, pauses and accelerated preview are editing choices. See [benchmarks](../README.md#benchmarks) for evaluation scope and [timing](../README.md#results-and-timing) for throughput measurements.
