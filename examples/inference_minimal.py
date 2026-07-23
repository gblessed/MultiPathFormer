"""Minimal local inference example.

This example assumes you have:
1. downloaded the released checkpoint into `weights/`, and
2. created JSON files containing an augmented prompt and first-step baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from multipathformer.inference import MultiPathFormerPredictor, prediction_to_rows


checkpoint = Path("weights/first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth")
artifacts = Path("weights/preprocessing_artifacts.json")
augmented_prompt = np.asarray(json.loads(Path("examples/augmented_prompt.json").read_text()), dtype=np.float32)
first_step_baseline = np.asarray(json.loads(Path("examples/first_step_baseline.json").read_text()), dtype=np.float32)

predictor = MultiPathFormerPredictor(checkpoint, artifacts_path=artifacts)
prediction = predictor.predict_from_augmented_prompt(augmented_prompt, first_step_baseline, max_steps=25)

for row in prediction_to_rows(prediction)[:5]:
    print(row)
