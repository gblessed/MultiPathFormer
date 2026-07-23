"""Checkpoint helpers for released MultiPathFormer weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import FOUNDATION_MODEL_CONFIG
from .model import FirstStepResidualPathDecoder


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Return a model state dict from a raw state dict or training checkpoint."""

    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable PyTorch state dict.")


def build_foundation_model(config: dict[str, Any] | None = None, device: str | torch.device | None = None):
    """Instantiate the released foundation architecture."""

    model_config = dict(FOUNDATION_MODEL_CONFIG)
    if config:
        model_config.update(config)
    model = FirstStepResidualPathDecoder(**model_config)
    if device is not None:
        model = model.to(torch.device(device))
    return model


def load_foundation_model(
    checkpoint_path: str | Path,
    config: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
):
    """Load a MultiPathFormer foundation checkpoint from disk."""

    device_obj = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint_path), device=str(device_obj))
    else:
        checkpoint = torch.load(checkpoint_path, map_location=device_obj)
        state_dict = extract_state_dict(checkpoint)
    model = build_foundation_model(config=config, device=device_obj)
    model.load_state_dict(state_dict, strict=strict)
    model.eval()
    return model


def save_release_artifacts(
    output_dir: str | Path,
    model_config: dict[str, Any],
    prompt_mean: np.ndarray,
    prompt_std: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save inference-side preprocessing artifacts next to a checkpoint."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model_config,
        "prompt_mean": np.asarray(prompt_mean, dtype=np.float32).tolist(),
        "prompt_std": np.asarray(prompt_std, dtype=np.float32).tolist(),
        "metadata": metadata or {},
    }
    artifact_path = output / "preprocessing_artifacts.json"
    artifact_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact_path


def load_release_artifacts(path: str | Path) -> dict[str, Any]:
    artifact_path = Path(path)
    data = json.loads(artifact_path.read_text(encoding="utf-8"))
    data["prompt_mean"] = np.asarray(data["prompt_mean"], dtype=np.float32)
    data["prompt_std"] = np.asarray(data["prompt_std"], dtype=np.float32)
    return data
