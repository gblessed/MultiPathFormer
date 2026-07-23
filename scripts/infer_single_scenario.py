#!/usr/bin/env python
"""Run MultiPathFormer inference from an already constructed augmented prompt."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from multipathformer.inference import MultiPathFormerPredictor, prediction_to_rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--artifacts", type=Path, help="Path to preprocessing_artifacts.json.")
    parser.add_argument("--augmented-prompt-json", required=True, type=Path, help="JSON list with the standardized or raw augmented prompt.")
    parser.add_argument("--first-step-baseline-json", required=True, type=Path, help="JSON list: [delay_us, power_scaled].")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--output", type=Path, default=Path("multipathformer_prediction.csv"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--non-strict", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    predictor = MultiPathFormerPredictor(args.checkpoint, artifacts_path=args.artifacts, device=args.device, strict=not args.non_strict)
    augmented_prompt = np.asarray(json.loads(args.augmented_prompt_json.read_text(encoding="utf-8")), dtype=np.float32)
    first_step_baseline = np.asarray(json.loads(args.first_step_baseline_json.read_text(encoding="utf-8")), dtype=np.float32)
    prediction = predictor.predict_from_augmented_prompt(augmented_prompt, first_step_baseline, max_steps=args.max_steps)
    rows = prediction_to_rows(prediction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} generated paths to {args.output}")


if __name__ == "__main__":
    main()
