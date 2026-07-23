#!/usr/bin/env python
"""Train the MultiPathFormer foundation model on one or more DeepMIMO scenarios."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import deepmimo as dm
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from multipathformer.config import FOUNDATION_MODEL_CONFIG, FOUNDATION_TRAINING_CONFIG, FOUNDATION_TRAINING_SCENARIOS
from multipathformer.corridor import FirstStepResidualDataset, build_first_step_assignments_with_corridor
from multipathformer.data import DeepMIMOPathDataset
from multipathformer.model import FirstStepResidualPathDecoder
from multipathformer.scene_features import SceneFeatureBank
from multipathformer.training import evaluate_generation_mae, train_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/foundation_27scenarios.yaml"))
    parser.add_argument("--scenario", action="append", help="Scenario name. Can be repeated.")
    parser.add_argument("--scenario-file", type=Path, help="Optional newline-delimited scenario list.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("weights"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-generation-eval", action="store_true")
    return parser.parse_args()


def load_config(path: Path):
    if path.exists():
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    return {"model": FOUNDATION_MODEL_CONFIG, "training": FOUNDATION_TRAINING_CONFIG, "scenarios": FOUNDATION_TRAINING_SCENARIOS}


def resolve_scenarios(args, config):
    scenarios = []
    if args.scenario:
        scenarios.extend(args.scenario)
    if args.scenario_file:
        scenarios.extend([line.strip() for line in args.scenario_file.read_text(encoding="utf-8").splitlines() if line.strip()])
    if not scenarios:
        scenarios = list(config["scenarios"])
    return scenarios


def group_name(scenarios):
    digest = hashlib.md5("||".join(sorted(scenarios)).encode("utf-8")).hexdigest()[:8]
    return f"{len(scenarios)}scenarios_{digest}" if len(scenarios) > 3 else "_".join(scenarios)


def make_concat_collate(reference_dataset):
    def collate_fn(batch):
        base_items = [item[0] for item in batch]
        aug_prompts = torch.stack([item[1] for item in batch], dim=0)
        first_step_baselines = torch.stack([item[2] for item in batch], dim=0)
        _, paths, path_lengths, interactions, env, env_prop, path_padding_mask = reference_dataset.base_dataset.collate_fn(base_items)
        return aug_prompts, paths, path_lengths, interactions, env, env_prop, path_padding_mask, first_step_baselines

    return collate_fn


def build_datasets(scenarios, train_cfg):
    train_wrappers = []
    val_wrappers = []
    prompt_artifacts = None
    for scenario_name in scenarios:
        print(f"Preparing scenario: {scenario_name}")
        dataset = dm.load(scenario_name)
        base_train = DeepMIMOPathDataset(
            dataset,
            train=True,
            split_by=train_cfg["split_by"],
            sort_by=train_cfg["sort_by"],
            pad_value=0,
            include_aod=True,
            train_ratio=float(train_cfg["train_ratio"]),
            seed=int(train_cfg["seed"]),
        )
        base_val = DeepMIMOPathDataset(
            dataset,
            train=False,
            split_by=train_cfg["split_by"],
            sort_by=train_cfg["sort_by"],
            pad_value=0,
            include_aod=True,
            train_ratio=float(train_cfg["train_ratio"]),
            seed=int(train_cfg["seed"]),
        )
        scene_bank = SceneFeatureBank.from_dataset(dataset, use_material_features=bool(train_cfg["use_material_features"]))
        train_aug, train_base, val_aug, val_base, artifacts = build_first_step_assignments_with_corridor(
            base_train,
            base_val,
            scene_bank,
            n_clusters=int(train_cfg["n_clusters"]),
            nearest_k=int(train_cfg["nearest_k"]),
            corridor_k=int(train_cfg["corridor_k"]),
            corridor_bins=int(train_cfg["corridor_bins"]),
        )
        if prompt_artifacts is None:
            prompt_artifacts = artifacts
        elif artifacts.prompt_dim != prompt_artifacts.prompt_dim:
            raise ValueError(f"Prompt dimension mismatch for {scenario_name}: {artifacts.prompt_dim} != {prompt_artifacts.prompt_dim}")
        train_wrappers.append(FirstStepResidualDataset(base_train, train_aug, train_base))
        val_wrappers.append(FirstStepResidualDataset(base_val, val_aug, val_base))
        print(f"  train={len(base_train)} val={len(base_val)} prompt_dim={artifacts.prompt_dim}")

    return ConcatDataset(train_wrappers), ConcatDataset(val_wrappers), make_concat_collate(train_wrappers[0]), prompt_artifacts


def main():
    args = parse_args()
    config = load_config(args.config)
    scenarios = resolve_scenarios(args, config)
    train_cfg = dict(config["training"])
    model_cfg = dict(config["model"])
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs

    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_data, val_data, collate_fn, prompt_artifacts = build_datasets(scenarios, train_cfg)
    model_cfg["prompt_dim"] = prompt_artifacts.prompt_dim
    model = FirstStepResidualPathDecoder(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=25, T_mult=1, eta_min=1e-8)
    train_loader = DataLoader(train_data, batch_size=int(train_cfg["batch_size"]), shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=int(train_cfg["batch_size"]), shuffle=False, collate_fn=collate_fn)

    experiment = f"first_step_residual_corridor_concat_{group_name(scenarios)}"
    checkpoint_path = args.checkpoint_dir / f"{experiment}_best_model_checkpoint.pth"
    train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        checkpoint_path=checkpoint_path,
        artifact_dir=args.artifact_dir,
        prompt_artifacts=prompt_artifacts,
        model_config=model_cfg,
        epochs=int(train_cfg["epochs"]),
        interaction_weight=float(train_cfg["interaction_weight"]),
        device=device,
    )
    if not args.skip_generation_eval:
        print(evaluate_generation_mae(model, val_loader, device=device))


if __name__ == "__main__":
    main()
