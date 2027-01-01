# Qwen2.5-VL prompts

[Video questions](../README.md#video-questions) · [Image questions](../README.md#image-questions) · [Prompt builders](#prompt-builders)

ROSE keeps the visual tokens from up to 32 sampled frames and reuses them
across questions about the same clip. The question and available measurements
determine which prompts the video reader sends.

| Video question | What Qwen receives |
| --- | --- |
| Reference view (`original`) | The video, a question-specific viewing instruction, an empty `graph` array and the choices. |
| Measured motion | The video and short comparisons derived from tracked motion. Qwen translates the comparisons into a motion label and then selects an option. |
| Viewpoint or visibility | The video and instructions to check the requested perspective or the presence of the subject. |

## Reference prompt

This example uses the bicycle question from the [README](../README.md#video-questions)
and a three-second time span. It shows the `original` route. The system message
describes the coordinate convention shared with the graph builder. This route
sends no object records or crops, so Qwen answers from the video.

### System message

> You are a careful video observer. Answer with the option letter alone.
> First locate the specified subject in the video. Check whether it exists.
> Choose the requested point of view and time interval. A camera following a subject can keep it centered. Compare it to fixed landmarks.
> The graph is incomplete. Check that a crop really shows the requested subject. It is a reference image, not a new moment.
> Size is in metres. Each motion row is [X,Y,Z,time] in metres and seconds relative to the FIRST camera axes.
> Even stationary subjects have a motion array. Before inferring travel, check whether typical positions near the beginning and end differ substantially compared with object size and measurement jitter.
> Ignore isolated jumps. Use late minus early, never the sign of the coordinate itself. Positive changes point right, down, farther along the original optical axis.
> Ground all other judgments in the video. Watch the whole subject relative to fixed landmarks, allowing for camera tracking.
> Facing and moving can differ. Compare early and late X of that same subject for lateral travel.
> Increasing X means right and decreasing X means left. Ignore small centroid jitter, moving parts and changes of visible surface.

### User message

The JSON is indented for readability. The processor expands the video
placeholder into the clip's visual tokens.

```json
{
  "scene": [
    {
      "seconds": [0.0, 3.0],
      "video": "<|vision_start|><|video_pad|><|vision_end|>"
    }
  ],
  "graph": [],
  "question": "Which direction is the bicycle moving in the image?",
  "choices": {
    "A": "left",
    "B": "right",
    "C": "stationary",
    "D": "no bicycle"
  }
}
```

The response is a single option letter. For example, if the bicycle moves
left in the image, the expected response is `A`.

## Image questions

The image reader can include a reference crop immediately before its object
record. The full image follows the records and defines the pixel coordinates
for placement questions. The system message is the same across image tasks.

> Answer the spatial question using the supplied visual evidence. Follow the requested answer format.

## Prompt builders

| Component | Source |
| --- | --- |
| Video route selection | [policy.py](../src/rose/qa/policy.py) |
| Reference instructions and JSON | [reference_prompt.py](../src/rose/qa/reference_prompt.py) |
| Motion and turning | [prompts.py](../src/rose/qa/prompts.py) and [rotation.py](../src/rose/qa/rotation.py) |
| Video tokens and decoding | [reader.py](../src/rose/qa/reader.py) and [tokens.py](../src/rose/qa/tokens.py) |
| Image prompts | [still.py](../src/rose/qa/still.py) |
