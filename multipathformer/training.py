"""Training and evaluation utilities for MultiPathFormer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from .checkpoint import save_release_artifacts
from .model import generate_paths_first_step_residual_batch


def masked_multipath_loss(
    outputs,
    targets,
    path_length_targets,
    interaction_targets,
    path_padding_mask=None,
    interaction_weight: float = 0.01,
):
    (
        delay_pred,
        power_pred,
        phase_sin_pred,
        phase_cos_pred,
        _phase_pred,
        az_sin_pred,
        az_cos_pred,
        _az_pred,
        el_sin_pred,
        el_cos_pred,
        _el_pred,
        aod_az_sin_pred,
        aod_az_cos_pred,
        _aod_az_pred,
        aod_el_sin_pred,
        aod_el_cos_pred,
        _aod_el_pred,
        path_length_pred,
        interaction_logits,
    ) = outputs

    delay_t = targets[:, :, 0]
    power_t = targets[:, :, 1]
    phase_t = targets[:, :, 2]
    aoa_az_t = targets[:, :, 3]
    aoa_el_t = targets[:, :, 4]
    aod_az_t = targets[:, :, 5]
    aod_el_t = targets[:, :, 6]
    mask = path_padding_mask[:, 1:] if path_padding_mask is not None else torch.ones_like(delay_t, dtype=torch.bool)

    def mse_masked(pred, target):
        return ((pred - target) ** 2)[mask].mean()

    loss = mse_masked(delay_pred, delay_t) + mse_masked(power_pred, power_t)
    loss = loss + 0.5 * (mse_masked(phase_sin_pred, torch.sin(phase_t)) + mse_masked(phase_cos_pred, torch.cos(phase_t)))
    loss = loss + 0.5 * (mse_masked(az_sin_pred, torch.sin(aoa_az_t)) + mse_masked(az_cos_pred, torch.cos(aoa_az_t)))
    loss = loss + 0.5 * (mse_masked(el_sin_pred, torch.sin(aoa_el_t)) + mse_masked(el_cos_pred, torch.cos(aoa_el_t)))
    loss = loss + 0.5 * (mse_masked(aod_az_sin_pred, torch.sin(aod_az_t)) + mse_masked(aod_az_cos_pred, torch.cos(aod_az_t)))
    loss = loss + 0.5 * (mse_masked(aod_el_sin_pred, torch.sin(aod_el_t)) + mse_masked(aod_el_cos_pred, torch.cos(aod_el_t)))
    loss = loss + 0.0 * ((path_length_targets - path_length_pred) ** 2).mean()

    interaction_mask = interaction_targets[:, :, 0] != -1
    if interaction_mask.any():
        loss_inter = F.binary_cross_entropy_with_logits(interaction_logits[interaction_mask], interaction_targets[interaction_mask])
        loss = loss + interaction_weight * loss_inter
    return loss


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    checkpoint_path,
    artifact_dir,
    prompt_artifacts,
    model_config,
    epochs: int = 300,
    interaction_weight: float = 0.01,
    device: str | torch.device = "cuda",
):
    """Train and save the best checkpoint by validation loss."""

    device = torch.device(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for prompts, paths, path_lengths, interactions, _env, _env_prop, path_padding_mask, first_step_baselines in tqdm(train_loader, desc=f"epoch {epoch:03d} train"):
            prompts = prompts.to(device)
            paths = paths.to(device)
            interactions = interactions.to(device)
            path_lengths = path_lengths.to(device)
            path_padding_mask = path_padding_mask.to(device)
            first_step_baselines = first_step_baselines.to(device)
            paths_in = paths[:, :-1, :]
            paths_out = paths[:, 1:, :]
            inter_in = interactions[:, :-1, :]
            inter_out = interactions[:, 1:, :]
            outputs = model(prompts, paths_in, inter_in, first_step_baselines)
            loss = masked_multipath_loss(outputs, paths_out, path_lengths, inter_out, path_padding_mask, interaction_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_loss = evaluate_teacher_forced_loss(model, val_loader, interaction_weight=interaction_weight, device=device)
        print(f"epoch {epoch:03d} train_loss={np.mean(train_losses):.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": best_val, "model_config": model_config}, checkpoint_path)
            save_release_artifacts(
                artifact_dir,
                model_config=model_config,
                prompt_mean=prompt_artifacts.prompt_mean,
                prompt_std=prompt_artifacts.prompt_std,
                metadata={"epoch": epoch, "best_val_loss": best_val},
            )
            print(f"saved best checkpoint: {checkpoint_path}")


@torch.no_grad()
def evaluate_teacher_forced_loss(model, loader, interaction_weight: float = 0.01, device: str | torch.device = "cuda") -> float:
    model.eval()
    losses = []
    for prompts, paths, path_lengths, interactions, _env, _env_prop, path_padding_mask, first_step_baselines in loader:
        prompts = prompts.to(device)
        paths = paths.to(device)
        interactions = interactions.to(device)
        path_lengths = path_lengths.to(device)
        path_padding_mask = path_padding_mask.to(device)
        first_step_baselines = first_step_baselines.to(device)
        outputs = model(prompts, paths[:, :-1, :], interactions[:, :-1, :], first_step_baselines)
        loss = masked_multipath_loss(outputs, paths[:, 1:, :], path_lengths, interactions[:, 1:, :], path_padding_mask, interaction_weight)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate_generation_mae(model, loader, max_generate: int = 25, device: str | torch.device = "cuda") -> dict[str, float]:
    model.eval()
    device = torch.device(device)
    metric_lists = {name: [] for name in ("delay_mae", "power_mae", "aoa_az_mae", "aoa_el_mae", "aod_az_mae", "aod_el_mae")}
    interaction_targets_all = []
    interaction_preds_all = []

    for prompts, paths, path_lengths, interactions, _env, _env_prop, _path_padding_mask, first_step_baselines in tqdm(loader, desc="generation eval"):
        prompts = prompts.to(device)
        paths = paths.to(device)
        path_lengths = path_lengths.to(device)
        interactions = interactions.to(device)
        first_step_baselines = first_step_baselines.to(device)
        generated, _path_counts, inter_pred = generate_paths_first_step_residual_batch(model, prompts, first_step_baselines, max_steps=max_generate)
        generated = generated.to(device)
        for batch_idx in range(prompts.size(0)):
            n_valid = int(round(path_lengths[batch_idx].item() * 25))
            gt = paths[batch_idx, 1 : 1 + n_valid, :7]
            gt_inter = interactions[batch_idx, 1 : 1 + n_valid, :]
            steps = min(gt.size(0), generated.size(1))
            pred = generated[batch_idx, :steps]
            gt = gt[:steps]
            metric_lists["delay_mae"].append(torch.mean(torch.abs(pred[:, 0] - gt[:, 0])).item())
            metric_lists["power_mae"].append(torch.mean(torch.abs((pred[:, 1] / 0.01) - (gt[:, 1] / 0.01))).item())
            for key, col in (("aoa_az_mae", 3), ("aoa_el_mae", 4), ("aod_az_mae", 5), ("aod_el_mae", 6)):
                diff = ((pred[:, col] / (np.pi / 180)) - (gt[:, col] / (np.pi / 180)) + 180) % 360 - 180
                metric_lists[key].append(torch.mean(torch.abs(diff)).item())
            valid_inter = gt_inter[:steps].detach().cpu()
            mask = valid_inter[:, 0] != -1
            if mask.any():
                interaction_targets_all.append(valid_inter[mask].numpy().astype(np.int32))
                interaction_preds_all.append(inter_pred[batch_idx, :steps][mask].numpy().astype(np.int32))

    out = {key: float(np.mean(values)) if values else float("nan") for key, values in metric_lists.items()}
    if interaction_targets_all:
        target = np.concatenate(interaction_targets_all, axis=0).reshape(-1)
        pred = np.concatenate(interaction_preds_all, axis=0).reshape(-1)
        out["interaction_accuracy"] = float(accuracy_score(target, pred))
        out["interaction_f1"] = float(f1_score(target, pred, zero_division=0))
    return out
