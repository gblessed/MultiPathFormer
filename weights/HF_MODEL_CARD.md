---
license: mit
library_name: pytorch
tags:
  - wireless
  - channel-modeling
  - foundation-model
  - deepmimo
---

# MultiPathFormer Foundation Checkpoint

This model card accompanies the released foundation checkpoint for:

**MultiPathFormer: A Foundation Model for Multipath Wireless Propagation**

## Model

- Architecture: first-step residual corridor-concat MultiPathFormer.
- Hidden dimension: 1024.
- Decoder layers: 12.
- Attention heads: 8.
- Prefix tokens: 4.
- Maximum generated paths: 25.
- Outputs: delay, scaled power, phase, AoA azimuth/elevation, AoD azimuth/elevation, and interaction labels.

## Training Data

The checkpoint was trained on 27 DeepMIMO ray-tracing scenarios listed in `configs/foundation_27scenarios.yaml`.

## Intended Use

The model is intended for research on geometry-aware wireless propagation modeling and downstream task reuse. It should be used with the preprocessing artifacts released alongside the checkpoint.

## Limitations

The checkpoint is trained on simulated ray-tracing data. It has not yet been validated as a standalone replacement for real-world measurement campaigns. Phase-accurate channel synthesis is especially sensitive and should be evaluated carefully for each use case.

## Files

- `first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth`
- `preprocessing_artifacts.json`
- Optional: `model.safetensors`
