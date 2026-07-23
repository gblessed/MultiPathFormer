#!/usr/bin/env python
"""Download released MultiPathFormer weights from Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="blessedg/multipathformer-foundation-27scenarios")
    parser.add_argument("--filename", default="first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth")
    parser.add_argument("--local-dir", type=Path, default=Path("weights"))
    return parser.parse_args()


def main():
    args = parse_args()
    path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        local_dir=args.local_dir,
        local_dir_use_symlinks=False,
    )
    print(path)


if __name__ == "__main__":
    main()
