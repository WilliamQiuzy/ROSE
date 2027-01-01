# Licensing and attribution

The root [MIT License](LICENSE) covers the original ROSE implementation in `src/rose`, its setup scripts and its documentation. Software and model files supplied by others retain their own terms. Installing the dependencies or downloading a checkpoint does not change its license.

## Bundled source

| Component | Scope | Terms |
| --- | --- | --- |
| [SAM 3](https://github.com/facebookresearch/sam3) by Meta | Multiplex tracking, segmentation and the vocabulary asset | [SAM License](third_party/sam3/LICENSE) |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) by ByteDance | Depth, camera estimation and alignment | [Apache License 2.0](third_party/depth_anything_3/LICENSE) and [alignment copy](third_party/da3_streaming/LICENSE) |

ROSE uses Meta's SAM Materials. Keep the SAM License with those materials and their derivatives. Research publications using the materials must acknowledge their use. The [source notes](third_party/README.md) identify local changes. Preserve all upstream notices, including those for adapted components, when redistributing source.

## External runtimes and weights

The source distribution excludes model weights, compiled attention kernels and datasets. Review the terms for each dependency and checkpoint separately.

- The [Ultralytics FastSAM runtime](https://www.ultralytics.com/license) has AGPL-3.0 and Enterprise licensing options. Assess the obligations for the combined application before redistribution or deployment. The MIT grant for ROSE does not resolve those obligations.
- [DA3NESTED-GIANT-LARGE](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) weights are marked [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This restricts commercial use of the default checkpoint.
- [SAM 3.1](https://huggingface.co/facebook/sam3.1) is subject to Meta's access conditions and license.
- [Qwen2.5-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct) lists Apache 2.0. Review the upstream releases for [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [DINOv2](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m) and [FlashAttention 3](https://huggingface.co/kernels-community/flash-attn3).
- Python packages are installed separately from [requirements.txt](requirements.txt). Each package retains its own license.

The research paper and any media processed with the software remain subject to their respective rights and terms.
