"""Inference API for MultiPathFormer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import load_foundation_model, load_release_artifacts
from .model import generate_paths_first_step_residual_batch
from .scene_features import SceneFeatureBank


@dataclass
class Prediction:
    paths: np.ndarray
    path_count: np.ndarray
    interactions: np.ndarray


class MultiPathFormerPredictor:
    """Small inference wrapper around the released first-step residual model."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        artifacts_path: str | Path | None = None,
        device: str | torch.device | None = None,
        strict: bool = True,
    ) -> None:
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.artifacts = load_release_artifacts(artifacts_path) if artifacts_path else None
        model_config = self.artifacts.get("model_config") if self.artifacts else None
        self.model = load_foundation_model(checkpoint_path, config=model_config, device=self.device, strict=strict)

    def _standardize_prompt(self, prompt: np.ndarray) -> np.ndarray:
        if self.artifacts is None:
            return prompt.astype(np.float32)
        mean = self.artifacts["prompt_mean"]
        std = self.artifacts["prompt_std"].copy()
        std[std < 1e-6] = 1.0
        return ((prompt - mean) / std).astype(np.float32)

    def predict_from_augmented_prompt(
        self,
        augmented_prompt: np.ndarray,
        first_step_baseline: np.ndarray,
        max_steps: int = 25,
    ) -> Prediction:
        prompt = self._standardize_prompt(np.asarray(augmented_prompt, dtype=np.float32))
        baseline = np.asarray(first_step_baseline, dtype=np.float32)
        prompts_t = torch.from_numpy(prompt[None, :]).to(self.device)
        baselines_t = torch.from_numpy(baseline[None, :]).to(self.device)
        paths, path_count, interactions = generate_paths_first_step_residual_batch(
            self.model,
            prompts_t,
            baselines_t,
            max_steps=max_steps,
        )
        return Prediction(
            paths=paths.numpy()[0],
            path_count=path_count.numpy()[0],
            interactions=interactions.numpy()[0],
        )

    def predict_from_geometry(
        self,
        tx_pos: np.ndarray,
        rx_pos: np.ndarray,
        first_step_baseline: np.ndarray,
        first_step_std: np.ndarray,
        scene_bank: SceneFeatureBank,
        nearest_k: int = 5,
        corridor_k: int = 5,
        corridor_bins: int = 8,
        max_steps: int = 25,
    ) -> Prediction:
        """Build the corridor-concat prompt from geometry and run generation.

        The first-step baseline/std should come from training-set nearest-cluster
        artifacts. If those artifacts are unavailable, pass a coarse domain prior
        and report that choice in experiments.
        """

        tx_pos = np.asarray(tx_pos, dtype=np.float32)
        rx_pos = np.asarray(rx_pos, dtype=np.float32)
        first_step_baseline = np.asarray(first_step_baseline, dtype=np.float32)
        first_step_std = np.asarray(first_step_std, dtype=np.float32)
        scene_features = scene_bank.build_feature_vector(
            tx_pos=tx_pos,
            rx_pos=rx_pos,
            nearest_k=nearest_k,
            corridor_k=corridor_k,
            corridor_bins=corridor_bins,
        )
        augmented_prompt = np.concatenate([tx_pos, rx_pos, first_step_baseline, first_step_std, scene_features])
        return self.predict_from_augmented_prompt(augmented_prompt, first_step_baseline, max_steps=max_steps)


def prediction_to_rows(prediction: Prediction) -> list[dict[str, Any]]:
    rows = []
    for idx, path in enumerate(prediction.paths):
        rows.append(
            {
                "path_index": idx,
                "delay_us": float(path[0]),
                "power_scaled": float(path[1]),
                "phase_rad": float(path[2]),
                "aoa_az_rad": float(path[3]),
                "aoa_el_rad": float(path[4]),
                "aod_az_rad": float(path[5]),
                "aod_el_rad": float(path[6]),
                "reflection": int(prediction.interactions[idx, 0]),
                "diffraction": int(prediction.interactions[idx, 1]),
                "scattering": int(prediction.interactions[idx, 2]),
                "transmission": int(prediction.interactions[idx, 3]),
            }
        )
    return rows
