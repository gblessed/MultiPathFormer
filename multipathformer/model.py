"""Model definition and autoregressive generation for MultiPathFormer."""

from __future__ import annotations

import torch
import torch.nn as nn


class PathDecoder(nn.Module):
    """Transformer decoder used by the first-step residual foundation model."""

    def __init__(
        self,
        prompt_dim: int = 6,
        hidden_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 4,
        max_T: int = 35,
        prefix_len: int = 4,
        pad_value: float = 500,
        include_aod: bool = False,
    ) -> None:
        super().__init__()
        self.pad_value = pad_value
        self.hidden_dim = hidden_dim
        self.prefix_len = prefix_len
        self.max_T = max_T
        self.include_aod = include_aod

        self.prompt_to_prefix = nn.Linear(prompt_dim, prefix_len * hidden_dim)
        self.path_in = nn.Linear(16 if include_aod else 12, hidden_dim)
        self.pos_emb = nn.Embedding(max_T, hidden_dim)
        self.interaction_head = nn.Linear(hidden_dim, 4)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=4 * hidden_dim,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        self.out_delay = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.out_power = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 10 if include_aod else 6),
        )
        self.pathcount_head = nn.Sequential(
            nn.Linear(prefix_len * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _embed_path_tokens(self, paths: torch.Tensor, interactions: torch.Tensor) -> torch.Tensor:
        phase = paths[:, :, 2]
        aoa_az = paths[:, :, 3]
        aoa_el = paths[:, :, 4]
        x_parts = [
            paths[:, :, 0],
            paths[:, :, 1],
            torch.sin(phase),
            torch.cos(phase),
            torch.sin(aoa_az),
            torch.cos(aoa_az),
            torch.sin(aoa_el),
            torch.cos(aoa_el),
        ]
        if self.include_aod:
            aod_az = paths[:, :, 5]
            aod_el = paths[:, :, 6]
            x_parts.extend([torch.sin(aod_az), torch.cos(aod_az), torch.sin(aod_el), torch.cos(aod_el)])

        x = torch.stack(x_parts, dim=-1)
        interactions_clean = interactions.clone()
        interactions_clean[interactions_clean == -1] = 0
        return torch.cat([x, interactions_clean], dim=-1)

    def forward_hidden(self, prompts: torch.Tensor, paths: torch.Tensor, interactions: torch.Tensor):
        batch_size, steps, _ = paths.shape
        prefix_raw = self.prompt_to_prefix(prompts)
        prefix = prefix_raw.view(batch_size, self.prefix_len, self.hidden_dim)

        x = self.path_in(self._embed_path_tokens(paths, interactions))
        pos = self.pos_emb(torch.arange(steps, device=x.device))
        x = x + pos
        causal_mask = torch.triu(torch.ones(steps, steps, device=x.device), diagonal=1).bool()
        h_paths = self.decoder(tgt=x, memory=prefix, tgt_mask=causal_mask)
        return h_paths, prefix.reshape(batch_size, -1)

    def forward(self, prompts: torch.Tensor, paths: torch.Tensor, interactions: torch.Tensor):
        h_paths, prefix_flat = self.forward_hidden(prompts, paths, interactions)
        out = self.out(h_paths)

        delay_pred = self.out_delay(h_paths).squeeze(-1)
        power_pred = self.out_power(h_paths).squeeze(-1)
        phase_sin_pred = out[:, :, 0]
        phase_cos_pred = out[:, :, 1]
        az_sin_pred = out[:, :, 2]
        az_cos_pred = out[:, :, 3]
        el_sin_pred = out[:, :, 4]
        el_cos_pred = out[:, :, 5]

        phase_pred = torch.atan2(phase_sin_pred, phase_cos_pred)
        az_pred = torch.atan2(az_sin_pred, az_cos_pred)
        el_pred = torch.atan2(el_sin_pred, el_cos_pred)
        pathcounts = self.pathcount_head(prefix_flat)
        interaction_logits = self.interaction_head(h_paths)

        if self.include_aod:
            aod_az_sin_pred = out[:, :, 6]
            aod_az_cos_pred = out[:, :, 7]
            aod_el_sin_pred = out[:, :, 8]
            aod_el_cos_pred = out[:, :, 9]
            aod_az_pred = torch.atan2(aod_az_sin_pred, aod_az_cos_pred)
            aod_el_pred = torch.atan2(aod_el_sin_pred, aod_el_cos_pred)
            return (
                delay_pred,
                power_pred,
                phase_sin_pred,
                phase_cos_pred,
                phase_pred,
                az_sin_pred,
                az_cos_pred,
                az_pred,
                el_sin_pred,
                el_cos_pred,
                el_pred,
                aod_az_sin_pred,
                aod_az_cos_pred,
                aod_az_pred,
                aod_el_sin_pred,
                aod_el_cos_pred,
                aod_el_pred,
                pathcounts,
                interaction_logits,
            )

        return (
            delay_pred,
            power_pred,
            phase_sin_pred,
            phase_cos_pred,
            phase_pred,
            az_sin_pred,
            az_cos_pred,
            az_pred,
            el_sin_pred,
            el_cos_pred,
            el_pred,
            pathcounts,
            interaction_logits,
        )


class FirstStepResidualPathDecoder(nn.Module):
    """Path decoder with first-step delay/power residual heads."""

    def __init__(
        self,
        prompt_dim: int = 10,
        hidden_dim: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        max_T: int = 26,
        prefix_len: int = 4,
        pad_value: float = 0,
        include_aod: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = PathDecoder(
            prompt_dim=prompt_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            max_T=max_T,
            prefix_len=prefix_len,
            pad_value=pad_value,
            include_aod=include_aod,
        )
        self.first_delay_residual_head = nn.Linear(hidden_dim, 1)
        self.first_power_residual_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        prompts: torch.Tensor,
        paths: torch.Tensor,
        interactions: torch.Tensor,
        first_step_baseline: torch.Tensor,
    ):
        h_paths, prefix_flat = self.backbone.forward_hidden(prompts, paths, interactions)
        out = self.backbone.out(h_paths)

        delay_pred = self.backbone.out_delay(h_paths).squeeze(-1)
        power_pred = self.backbone.out_power(h_paths).squeeze(-1)
        delay_pred = delay_pred.clone()
        power_pred = power_pred.clone()
        delay_pred[:, 0] = first_step_baseline[:, 0] + self.first_delay_residual_head(h_paths[:, 0, :]).squeeze(-1)
        power_pred[:, 0] = first_step_baseline[:, 1] + self.first_power_residual_head(h_paths[:, 0, :]).squeeze(-1)

        phase_sin_pred = out[:, :, 0]
        phase_cos_pred = out[:, :, 1]
        az_sin_pred = out[:, :, 2]
        az_cos_pred = out[:, :, 3]
        el_sin_pred = out[:, :, 4]
        el_cos_pred = out[:, :, 5]
        aod_az_sin_pred = out[:, :, 6]
        aod_az_cos_pred = out[:, :, 7]
        aod_el_sin_pred = out[:, :, 8]
        aod_el_cos_pred = out[:, :, 9]

        return (
            delay_pred,
            power_pred,
            phase_sin_pred,
            phase_cos_pred,
            torch.atan2(phase_sin_pred, phase_cos_pred),
            az_sin_pred,
            az_cos_pred,
            torch.atan2(az_sin_pred, az_cos_pred),
            el_sin_pred,
            el_cos_pred,
            torch.atan2(el_sin_pred, el_cos_pred),
            aod_az_sin_pred,
            aod_az_cos_pred,
            torch.atan2(aod_az_sin_pred, aod_az_cos_pred),
            aod_el_sin_pred,
            aod_el_cos_pred,
            torch.atan2(aod_el_sin_pred, aod_el_cos_pred),
            self.backbone.pathcount_head(prefix_flat),
            self.backbone.interaction_head(h_paths),
        )


@torch.no_grad()
def generate_paths_first_step_residual_batch(
    model: FirstStepResidualPathDecoder,
    prompts: torch.Tensor,
    first_step_baselines: torch.Tensor,
    max_steps: int = 25,
):
    """Autoregressively generate up to `max_steps` multipath components."""

    model.eval()
    device = next(model.parameters()).device
    prompts = prompts.to(device)
    first_step_baselines = first_step_baselines.to(device)
    cur = torch.zeros(prompts.shape[0], 1, 7, device=device, dtype=prompts.dtype)
    inter_str = -1 * torch.ones(prompts.shape[0], 1, 4, device=device, dtype=prompts.dtype)

    outputs = []
    outputs_inter = []
    pathcounts = None
    for _ in range(max_steps):
        (
            delay,
            power,
            _phase_sin,
            _phase_cos,
            phase,
            _az_sin,
            _az_cos,
            az,
            _el_sin,
            _el_cos,
            el,
            _aod_az_sin,
            _aod_az_cos,
            aod_az,
            _aod_el_sin,
            _aod_el_cos,
            aod_el,
            pathcounts,
            interaction_logits,
        ) = model(prompts, cur, inter_str, first_step_baselines)

        next_path = torch.stack(
            [
                delay[:, -1],
                power[:, -1],
                phase[:, -1],
                az[:, -1],
                el[:, -1],
                aod_az[:, -1],
                aod_el[:, -1],
            ],
            dim=-1,
        )
        interaction_t = (torch.sigmoid(interaction_logits[:, -1]) > 0.5).float()
        outputs.append(next_path)
        outputs_inter.append(interaction_t)
        cur = torch.cat([cur, next_path.unsqueeze(1)], dim=1)
        inter_str = torch.cat([inter_str, interaction_t.unsqueeze(1)], dim=1)

    return (
        torch.stack(outputs, dim=1).detach().cpu(),
        pathcounts.detach().cpu(),
        torch.stack(outputs_inter, dim=1).detach().cpu(),
    )
