# MultiPathFormer Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean paper-release repository for MultiPathFormer with training, inference, documentation, and external foundation-weight packaging.

**Architecture:** The release repo exposes a small Python package (`multipathformer`) containing the model, DeepMIMO dataset wrapper, corridor/environment feature builder, checkpoint helpers, and inference API. CLI scripts call those package modules; the large foundation checkpoint is distributed externally through Hugging Face Hub or a release asset.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, pandas, scikit-learn, DeepMIMO, optional Hugging Face Hub, optional safetensors.

## Global Constraints

- Do not commit raw DeepMIMO datasets, logs, notebooks, or checkpoints into Git.
- Keep model weights outside Git history; use Hugging Face Hub, GitHub Releases, or local paths.
- Preserve the released foundation architecture: first-step residual corridor-concat decoder, hidden dimension 1024, 12 decoder layers, 8 attention heads, prefix length 4, AOD enabled.
- Keep inference separate from training so reviewers can run a pretrained model without launching training.
- Include the 27 foundation training scenarios and the unseen-scenario split metadata used in the paper.

---

### Task 1: Package Skeleton

**Files:**
- Create: `multipathformer/__init__.py`
- Create: `multipathformer/config.py`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `LICENSE`
- Create: `CITATION.cff`

**Interfaces:**
- Produces: package metadata, default config, install/runtime requirements.

- [x] **Step 1: Create package and metadata files**

- [x] **Step 2: Verify repository file listing**

Run: `find /home/blessedg/MultiPathFormer-release -maxdepth 2 -type f | sort`

Expected: package, script, config, docs, and metadata files are visible.

### Task 2: Core Model and Inference

**Files:**
- Create: `multipathformer/model.py`
- Create: `multipathformer/checkpoint.py`
- Create: `multipathformer/inference.py`
- Create: `scripts/infer_single_scenario.py`

**Interfaces:**
- Produces: `FirstStepResidualPathDecoder`, `generate_paths_first_step_residual_batch`, `load_foundation_model`, `MultiPathFormerPredictor`.

- [x] **Step 1: Port the exact first-step residual decoder architecture**

- [x] **Step 2: Add checkpoint loading that accepts both `model_state_dict` checkpoints and raw state dicts**

- [x] **Step 3: Add inference CLI with JSON/CSV output**

### Task 3: Data and Training

**Files:**
- Create: `multipathformer/data.py`
- Create: `multipathformer/scene_features.py`
- Create: `multipathformer/corridor.py`
- Create: `multipathformer/training.py`
- Create: `scripts/train_foundation.py`

**Interfaces:**
- Produces: DeepMIMO sequence dataset, corridor-concat prompt builder, training/evaluation loop.

- [x] **Step 1: Port the DeepMIMO sequence conversion used by the paper**

- [x] **Step 2: Save prompt standardizer artifacts required for future inference**

- [x] **Step 3: Add a clean foundation-training CLI**

### Task 4: Weight Packaging and Documentation

**Files:**
- Create: `scripts/download_weights.py`
- Create: `scripts/convert_checkpoint_to_safetensors.py`
- Create: `weights/README.md`
- Create: `configs/foundation_27scenarios.yaml`
- Create: `README.md`
- Create: `examples/train_foundation_example.sh`
- Create: `examples/inference_minimal.py`

**Interfaces:**
- Produces: release README, HF download helper, checkpoint conversion helper, training/inference examples.

- [x] **Step 1: Document GitHub plus Hugging Face release flow**

- [x] **Step 2: Add config with foundation scenario list and architecture**

- [x] **Step 3: Add examples for training and inference**

### Task 5: Smoke Verification

**Files:**
- Create: `tests/test_model_smoke.py`

**Interfaces:**
- Consumes: package model and generation functions.
- Produces: lightweight shape test without DeepMIMO data or large weights.

- [x] **Step 1: Add toy forward/generation test**

- [ ] **Step 2: Run syntax/smoke checks in the `pathformer` environment**

Run: `/home/blessedg/miniconda3/envs/pathformer/bin/python -m pytest /home/blessedg/MultiPathFormer-release/tests -q`

Expected: smoke test passes, or reports only missing optional test dependencies.
