#!/usr/bin/env python
"""Convert the released PyTorch checkpoint to a state-dict-only safetensors file."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from multipathformer.checkpoint import extract_state_dict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("weights/model.safetensors"))
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state_dict = extract_state_dict(checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(args.output))
    print(f"Saved {len(state_dict)} tensors to {args.output}")


if __name__ == "__main__":
    main()
