"""DeepMIMO sequence dataset used for MultiPathFormer training/evaluation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


class DeepMIMOPathDataset(torch.utils.data.Dataset):
    """Convert DeepMIMO ray-tracing outputs into autoregressive path sequences."""

    def __init__(
        self,
        scenario,
        seed: int = 42,
        pad_value: float = 0,
        train: bool = True,
        split_by: str = "user",
        train_ratio: float = 0.8,
        sort_by: str = "power",
        include_aod: bool = True,
    ) -> None:
        self.dataset = scenario
        self.pad_value = pad_value
        self.split_by = split_by
        self.sort_by = sort_by
        self.include_aod = include_aod
        self.dataset_filtered = defaultdict(list)

        if isinstance(self.dataset.n_ue, int):
            self.dataset = [self.dataset]

        if split_by == "Tx":
            tx_indices = list(range(len(self.dataset)))
            split_idx = int(train_ratio * len(tx_indices))
            tx_indices = tx_indices[:split_idx] if train else tx_indices[split_idx:]
            for tx in tx_indices:
                self._collect_tx_samples(tx, np.where(self.dataset[tx].los != -1)[0])
        elif split_by == "user":
            for tx in range(len(self.dataset)):
                n_ue = self.dataset[tx].n_ue
                indices = np.arange(n_ue)
                np.random.seed(seed + tx)
                np.random.shuffle(indices)
                split_idx = int(train_ratio * len(indices))
                indices = indices[:split_idx] if train else indices[split_idx:]
                use_indices = self.dataset[tx].los != -1
                indices = np.asarray([idx for idx in indices if use_indices[idx]], dtype=np.int64)
                self._collect_tx_samples(tx, indices)
        else:
            raise ValueError(f"Unsupported split_by={split_by!r}; use 'user' or 'Tx'.")

        first_key = next(iter(self.dataset_filtered))
        self.total_length = len(self.dataset_filtered[first_key])

    def _collect_tx_samples(self, tx: int, indices: np.ndarray) -> None:
        n_ue = self.dataset[tx].n_ue
        for key in self.dataset[tx]:
            if key in {"txrx", "load_params", "name", "rt_params", "n_ue"}:
                continue
            if key == "scene":
                scene = self.dataset[tx][key]
                self.dataset_filtered["num_materials"].extend([len(scene.objects)] * len(indices))
                bbox_size = abs(scene.bounding_box.bounds[1] - scene.bounding_box.bounds[0]).tolist()
                self.dataset_filtered["bounding_box"].extend([bbox_size] * len(indices))
            elif key == "materials":
                material_props = []
                scattering_model = {None: 0, "none": 0, "directive": 1}
                for material in self.dataset[tx][key]:
                    material_props.append(
                        [
                            getattr(material, "permittivity", 0.0),
                            getattr(material, "conductivity", 0.0),
                            getattr(material, "scattering_coefficient", 0.0),
                            scattering_model.get(getattr(material, "scattering_model", None), 0),
                            getattr(material, "thickness", 0.0),
                            getattr(material, "roughness", 0.0),
                        ]
                    )
                self.dataset_filtered["material_properties"].extend([material_props] * len(indices))
            elif hasattr(self.dataset[tx][key], "shape") and self.dataset[tx][key].shape[0] == n_ue:
                self.dataset_filtered[key].extend(self.dataset[tx][key][indices].tolist())

        tx_pos = np.asarray(self.dataset[tx]["tx_pos"])
        if tx_pos.ndim == 1:
            tiled_tx = np.repeat(tx_pos[None, :], len(indices), axis=0)
        else:
            tiled_tx = np.repeat(tx_pos, len(indices), axis=0)
        self.dataset_filtered["tx_pos"].extend(tiled_tx.tolist())

    @staticmethod
    def decode_interaction_to_multilabel(inter_code) -> np.ndarray:
        if np.isnan(inter_code):
            return np.array([-1, -1, -1, -1], dtype=np.float32)
        multi_label = np.zeros(4, dtype=np.float32)
        for digit in str(int(inter_code)):
            if digit == "1":
                multi_label[0] = 1
            elif digit == "2":
                multi_label[1] = 1
            elif digit == "3":
                multi_label[2] = 1
            elif digit == "4":
                multi_label[3] = 1
        return multi_label

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        prompt = []
        for key in ("tx_pos", "rx_pos"):
            prompt.extend(self.dataset_filtered[key][idx])

        if self.sort_by == "power":
            sorted_indices = np.argsort(-np.asarray(self.dataset_filtered["power"][idx]))
        elif self.sort_by == "delay":
            sorted_indices = np.argsort(np.asarray(self.dataset_filtered["delay"][idx]))
        else:
            raise ValueError(f"Unsupported sort_by={self.sort_by!r}; use 'power' or 'delay'.")

        path_keys = ["delay", "power", "phase", "aoa_az", "aoa_el"]
        if self.include_aod:
            path_keys.extend(["aod_az", "aod_el"])

        paths = [[0.0] * len(path_keys)]
        interactions = [[-1, -1, -1, -1]]
        valid_paths = 0

        for path_idx in sorted_indices:
            output = []
            broken = False
            for key in path_keys:
                value = self.dataset_filtered[key][idx][path_idx]
                if np.isnan(value):
                    broken = True
                    break
                if key == "delay":
                    value = value * 1e6
                elif key == "power":
                    value = value * 0.01
                elif key in {"phase", "aoa_az", "aoa_el", "aod_az", "aod_el"}:
                    value = value * (np.pi / 180)
                output.append(value)
            if broken:
                continue
            valid_paths += 1
            paths.append(output)
            interactions.append(self.decode_interaction_to_multilabel(self.dataset_filtered["inter"][idx][path_idx]))

        environment = [self.dataset_filtered["num_materials"][idx], *self.dataset_filtered["bounding_box"][idx]]
        material_props = self.dataset_filtered["material_properties"][idx]
        return (
            torch.tensor(prompt, dtype=torch.float32),
            torch.tensor(paths, dtype=torch.float32),
            torch.tensor([valid_paths], dtype=torch.float32) / 25.0,
            torch.tensor(np.asarray(interactions), dtype=torch.float32),
            torch.tensor(environment, dtype=torch.float32),
            torch.tensor(material_props, dtype=torch.float32),
        )

    def collate_fn(self, batch):
        batch_prompts = torch.stack([item[0] for item in batch], dim=0)
        batch_paths_raw = [item[1] for item in batch]
        path_lengths = torch.tensor([paths.size(0) for paths in batch_paths_raw], dtype=torch.long)
        max_len = int(path_lengths.max().item())
        path_padding_mask = torch.arange(max_len) < path_lengths.unsqueeze(1)
        batch_paths = torch.nn.utils.rnn.pad_sequence(batch_paths_raw, batch_first=True, padding_value=self.pad_value)
        batch_num_paths = torch.nn.utils.rnn.pad_sequence([item[2] for item in batch], batch_first=True, padding_value=0)
        batch_interactions = torch.nn.utils.rnn.pad_sequence([item[3] for item in batch], batch_first=True, padding_value=-1)
        batch_environment = torch.stack([item[4] for item in batch], dim=0)
        batch_material_props = torch.nn.utils.rnn.pad_sequence([item[5] for item in batch], batch_first=True, padding_value=0)
        return batch_prompts, batch_paths, batch_num_paths, batch_interactions, batch_environment, batch_material_props, path_padding_mask
