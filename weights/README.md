# MultiPathFormer Weights

The released foundation checkpoint is intentionally not committed to this Git repository.

Recommended hosting:

- Hugging Face Hub model repo: `blessedg/multipathformer-foundation-27scenarios`
- Filename: `first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth`
- Local research checkpoint source:
  `/home/blessedg/Pathformer/checkpoints_first_step_residual_corridor_concat_200/first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth`

Expected companion files:

- `preprocessing_artifacts.json`: prompt mean/std and model config.
- `model.safetensors`: optional state-dict-only conversion for safer distribution.

Download after the model repo is created:

```bash
python scripts/download_weights.py \
  --repo-id blessedg/multipathformer-foundation-27scenarios \
  --local-dir weights
```

Optional safetensors conversion:

```bash
python scripts/convert_checkpoint_to_safetensors.py \
  --checkpoint weights/first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth \
  --output weights/model.safetensors
```
