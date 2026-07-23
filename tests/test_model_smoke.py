import torch

from multipathformer.model import FirstStepResidualPathDecoder, generate_paths_first_step_residual_batch


def test_first_step_residual_decoder_forward_shapes():
    model = FirstStepResidualPathDecoder(
        prompt_dim=136,
        hidden_dim=32,
        n_layers=1,
        n_heads=4,
        max_T=26,
        prefix_len=4,
        include_aod=True,
    )
    prompts = torch.randn(2, 136)
    paths = torch.zeros(2, 4, 7)
    interactions = -1 * torch.ones(2, 4, 4)
    baselines = torch.zeros(2, 2)

    outputs = model(prompts, paths, interactions, baselines)

    assert outputs[0].shape == (2, 4)
    assert outputs[1].shape == (2, 4)
    assert outputs[17].shape == (2, 1)
    assert outputs[18].shape == (2, 4, 4)


def test_autoregressive_generation_shapes():
    model = FirstStepResidualPathDecoder(
        prompt_dim=136,
        hidden_dim=32,
        n_layers=1,
        n_heads=4,
        max_T=26,
        prefix_len=4,
        include_aod=True,
    )
    prompts = torch.randn(3, 136)
    baselines = torch.zeros(3, 2)

    paths, path_counts, interactions = generate_paths_first_step_residual_batch(model, prompts, baselines, max_steps=5)

    assert paths.shape == (3, 5, 7)
    assert path_counts.shape == (3, 1)
    assert interactions.shape == (3, 5, 4)
