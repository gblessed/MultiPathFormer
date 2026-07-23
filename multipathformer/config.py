"""Default configuration for the released MultiPathFormer foundation model."""

from __future__ import annotations

FOUNDATION_TRAINING_SCENARIOS = [
    "city_0_newyork_3p5_s",
    "city_1_losangeles_3p5",
    "city_2_chicago_3p5",
    "city_3_houston_3p5",
    "city_4_phoenix_3p5",
    "city_5_philadelphia_3p5",
    "city_6_miami_3p5",
    "city_7_sandiego_3p5",
    "city_8_dallas_3p5",
    "city_9_sanfrancisco_3p5",
    "city_10_austin_3p5",
    "city_11_santaclara_3p5",
    "city_12_fortworth_3p5",
    "city_13_columbus_3p5",
    "city_17_seattle_3p5_s",
    "city_18_denver_3p5",
    "city_19_oklahoma_3p5_s",
    "city_16_sanfrancisco_3p5_lwm",
    "city_23_beijing_3p5",
    "city_31_barcelona_3p5",
    "city_35_san_francisco_3p5",
    "city_47_chicago_3p5",
    "city_89_nairobi_3p5",
    "city_91_xiangyang_3p5",
    "city_92_sãopaulo_3p5",
    "boston5g_3p5",
    "city_86_ankara_3p5",
]

FOUNDATION_MODEL_CONFIG = {
    "prompt_dim": 136,
    "hidden_dim": 1024,
    "n_layers": 12,
    "n_heads": 8,
    "max_T": 26,
    "prefix_len": 4,
    "pad_value": 0,
    "include_aod": True,
}

FOUNDATION_TRAINING_CONFIG = {
    "batch_size": 128,
    "learning_rate": 2e-5,
    "epochs": 300,
    "interaction_weight": 0.01,
    "n_clusters": 25,
    "nearest_k": 5,
    "corridor_k": 5,
    "corridor_bins": 8,
    "use_material_features": True,
    "sort_by": "power",
    "split_by": "user",
    "train_ratio": 0.8,
    "seed": 42,
}

INTERACTION_LABELS = ("Reflection", "Diffraction", "Scattering", "Transmission")
