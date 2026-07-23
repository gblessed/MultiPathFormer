"""First-step cluster baselines plus corridor-concat prompt features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans

from .scene_features import SceneFeatureBank


@dataclass
class PromptArtifacts:
    prompt_mean: np.ndarray
    prompt_std: np.ndarray
    prompt_dim: int


class FirstStepResidualDataset(torch.utils.data.Dataset):
    """Wrap a base path dataset with augmented prompts and first-step baselines."""

    def __init__(self, base_dataset, augmented_prompts, first_step_baselines):
        self.base_dataset = base_dataset
        self.augmented_prompts = augmented_prompts
        self.first_step_baselines = first_step_baselines

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        return self.base_dataset[idx], self.augmented_prompts[idx], self.first_step_baselines[idx]

    def collate_fn(self, batch):
        base_items = [item[0] for item in batch]
        aug_prompts = torch.stack([item[1] for item in batch], dim=0)
        first_step_baselines = torch.stack([item[2] for item in batch], dim=0)
        _, paths, path_lengths, interactions, env, env_prop, path_padding_mask = self.base_dataset.collate_fn(base_items)
        return aug_prompts, paths, path_lengths, interactions, env, env_prop, path_padding_mask, first_step_baselines


def _extract_first_step_metadata(seq_dataset, scene_bank: SceneFeatureBank, nearest_k: int, corridor_k: int, corridor_bins: int, radii):
    samples = []
    for idx in range(len(seq_dataset)):
        prompt, paths, *_ = seq_dataset[idx]
        tx_pos = np.asarray(seq_dataset.dataset_filtered["tx_pos"][idx], dtype=np.float32)
        rx_pos = np.asarray(seq_dataset.dataset_filtered["rx_pos"][idx], dtype=np.float32)
        first_target = paths[1, :2].numpy().astype(np.float32) if paths.shape[0] > 1 else np.zeros(2, dtype=np.float32)
        scene_features = scene_bank.build_feature_vector(
            tx_pos=tx_pos,
            rx_pos=rx_pos,
            nearest_k=nearest_k,
            corridor_k=corridor_k,
            radii=radii,
            corridor_bins=corridor_bins,
        )
        samples.append(
            {
                "tx_key": tuple(tx_pos.tolist()),
                "tx_pos": tx_pos,
                "rx_pos": rx_pos,
                "prompt": prompt.numpy().astype(np.float32),
                "first_target": first_target,
                "scene_features": scene_features,
            }
        )
    return samples


def _compute_cluster_stats(targets: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    stds = np.zeros_like(centers, dtype=np.float32)
    for cluster_idx in range(centers.shape[0]):
        members = targets[labels == cluster_idx]
        if len(members) > 0:
            stds[cluster_idx] = members.std(axis=0).astype(np.float32)
    return stds


def _fit_standardizer(tensor_list):
    arr = np.stack([tensor.numpy() for tensor in tensor_list], axis=0).astype(np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_standardizer(tensor_list, mean, std):
    out = []
    for tensor in tensor_list:
        arr = tensor.numpy().astype(np.float32)
        out.append(torch.from_numpy(((arr - mean) / std).astype(np.float32)))
    return out


def build_first_step_assignments_with_corridor(
    train_data,
    val_data,
    scene_bank: SceneFeatureBank,
    n_clusters: int,
    nearest_k: int = 5,
    corridor_k: int = 5,
    corridor_bins: int = 8,
    radii=(25.0, 50.0, 100.0),
):
    """Create standardized augmented prompts and first-step residual baselines."""

    train_meta = _extract_first_step_metadata(train_data, scene_bank, nearest_k, corridor_k, corridor_bins, radii)
    val_meta = _extract_first_step_metadata(val_data, scene_bank, nearest_k, corridor_k, corridor_bins, radii)
    train_aug_prompts = [None] * len(train_meta)
    train_baselines = [None] * len(train_meta)
    val_aug_prompts = [None] * len(val_meta)
    val_baselines = [None] * len(val_meta)

    train_groups = {}
    for idx, sample in enumerate(train_meta):
        group = train_groups.setdefault(sample["tx_key"], {"indices": [], "rx_pos": [], "targets": []})
        group["indices"].append(idx)
        group["rx_pos"].append(sample["rx_pos"])
        group["targets"].append(sample["first_target"])

    val_groups = {}
    for idx, sample in enumerate(val_meta):
        group = val_groups.setdefault(sample["tx_key"], {"indices": [], "rx_pos": []})
        group["indices"].append(idx)
        group["rx_pos"].append(sample["rx_pos"])

    for tx_key, group in train_groups.items():
        rx_pos = np.stack(group["rx_pos"], axis=0).astype(np.float32)
        targets = np.stack(group["targets"], axis=0).astype(np.float32)
        k_eff = min(n_clusters, len(targets))
        labels = KMeans(n_clusters=k_eff, random_state=42, n_init=10).fit_predict(targets)
        centers = np.stack([targets[labels == k].mean(axis=0) for k in range(k_eff)], axis=0).astype(np.float32)
        stds = _compute_cluster_stats(targets, labels, centers)

        for local_idx, dataset_idx in enumerate(group["indices"]):
            sample = train_meta[dataset_idx]
            baseline = centers[labels[local_idx]]
            std = stds[labels[local_idx]]
            train_aug_prompts[dataset_idx] = torch.from_numpy(
                np.concatenate([sample["prompt"], baseline, std, sample["scene_features"]], axis=0).astype(np.float32)
            )
            train_baselines[dataset_idx] = torch.from_numpy(baseline.astype(np.float32))

        if tx_key not in val_groups:
            continue
        val_rx = np.stack(val_groups[tx_key]["rx_pos"], axis=0).astype(np.float32)
        dists = np.sum((val_rx[:, None, :] - rx_pos[None, :, :]) ** 2, axis=2)
        assigned_labels = labels[np.argmin(dists, axis=1)]
        for local_idx, dataset_idx in enumerate(val_groups[tx_key]["indices"]):
            sample = val_meta[dataset_idx]
            baseline = centers[assigned_labels[local_idx]]
            std = stds[assigned_labels[local_idx]]
            val_aug_prompts[dataset_idx] = torch.from_numpy(
                np.concatenate([sample["prompt"], baseline, std, sample["scene_features"]], axis=0).astype(np.float32)
            )
            val_baselines[dataset_idx] = torch.from_numpy(baseline.astype(np.float32))

    for idx, prompt in enumerate(train_aug_prompts):
        if prompt is None:
            sample = train_meta[idx]
            zeros = np.zeros(4, dtype=np.float32)
            train_aug_prompts[idx] = torch.from_numpy(np.concatenate([sample["prompt"], zeros, sample["scene_features"]]).astype(np.float32))
            train_baselines[idx] = torch.zeros(2, dtype=torch.float32)
    for idx, prompt in enumerate(val_aug_prompts):
        if prompt is None:
            sample = val_meta[idx]
            zeros = np.zeros(4, dtype=np.float32)
            val_aug_prompts[idx] = torch.from_numpy(np.concatenate([sample["prompt"], zeros, sample["scene_features"]]).astype(np.float32))
            val_baselines[idx] = torch.zeros(2, dtype=torch.float32)

    prompt_mean, prompt_std = _fit_standardizer(train_aug_prompts)
    train_aug_prompts = _apply_standardizer(train_aug_prompts, prompt_mean, prompt_std)
    val_aug_prompts = _apply_standardizer(val_aug_prompts, prompt_mean, prompt_std)
    artifacts = PromptArtifacts(prompt_mean=prompt_mean, prompt_std=prompt_std, prompt_dim=int(prompt_mean.shape[0]))
    return train_aug_prompts, train_baselines, val_aug_prompts, val_baselines, artifacts
