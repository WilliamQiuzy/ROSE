# Perception source

Add this directory to `PYTHONPATH` as described in the [setup instructions](../README.md#setup). The included files form the runtime subset used by ROSE. Retain the license files and copyright notices when copying it.

## SAM 3

[Upstream](https://github.com/facebookresearch/sam3) · [SAM License](sam3/LICENSE)

The multiplex builder loads the merged checkpoint after assembling the tracker and detector. The multiplex module checks that CUDA is available before querying device properties to enable TF32. The attention module accepts a ROSE inference function for scaled dot-product attention. The implementation retains Meta's vocabulary, multiplex state management and the modules under `sam3/train` imported by the inference package for mask processing and data structures.

## Depth Anything 3

[Upstream](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Apache License 2.0](depth_anything_3/LICENSE)

The API limits autocasting to CUDA, synchronizes the active stream and makes processed image retention optional. It loads the optional export libraries only when exporting a reconstruction. Long clips use the [streaming alignment utility](da3_streaming/loop_utils/alignment_torch.py). The input processor, pose alignment, logger, reconstruction I/O and streaming alignment modules omit standalone entry points. Changes are marked in the affected files. Whitespace was normalized in the DA3 model, reference view selector and ray utilities.
