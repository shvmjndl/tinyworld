# TinyWorld

Latent video world model trained locally on a **16GB Mac** — procedural single-object physics at 64×64.

**Pipeline:** RGB video → frozen SD VAE → latent patches → causal ST-transformer → predict future latents → decode

## Architecture

```mermaid
flowchart LR
  subgraph data [Data]
    P[Procedural clips\n1 shape / clip]
  end

  subgraph encode [Frozen encoder]
    VAE[SD VAE ft-mse\n8× spatial downsample]
  end

  subgraph model [Trainable ~113M]
    PE[Patch embed\n2×2 on 8×8 latents]
    ST[ST-transformer ×12\nspatial → temporal → FFN]
    HEAD[Patch head\nnext-frame latents]
  end

  subgraph decode [Frozen decoder]
    DEC[VAE decode]
  end

  P --> VAE --> PE --> ST --> HEAD
  HEAD --> DEC --> OUT[Predicted RGB rollout]
```

### End-to-end flow

| Stage | Input | Output |
|-------|--------|--------|
| **VAE encode** | `[B, T, 3, 64, 64]` RGB in `[-1, 1]` | `[B, T, 4, 8, 8]` latents |
| **Patchify** | 2×2 conv on latents | `[B, T, 16, 768]` tokens (4×4 grid) |
| **ST-transformer** | token sequence | contextualized tokens |
| **Head** | tokens at `t` | predicted latents at `t+1` |
| **VAE decode** | rolled-out latents | side-by-side GT \| pred GIF |

At 64px the VAE produces an **8×8** latent grid. With `patch_size: 2` that becomes a **4×4 = 16** token grid per frame — small enough to train on laptop memory.

### ST-transformer block

Each of the 12 layers applies **factorized** attention (see `src/tinyworld/model.py`):

1. **Spatial attention** — self-attention over the 16 patches within each frame  
2. **Temporal attention** — causal self-attention over frames (no peeking at the future)  
3. **FFN** — MLP with pre-norm residuals  

The model is trained to predict **absolute next-frame latents** (`predict_delta: false`).

### Training objective

- **1-step dynamics loss** — MSE between predicted and ground-truth next latents  
- **Motion-weighted MSE** — higher weight where latents change (`motion_loss_boost: 4.0`) so the model learns motion, not “predict nothing moved”  
- **Short rollout loss** — 2-step autoregressive unroll during training (`rollout_train_steps: 2`) with truncated BPTT (`rollout_detach_history: true`) to save memory on MPS  

Latents are **pre-cached** before training so the frozen VAE is not run every step.

### Inference / eval

Given `context_frames` ground-truth latents, the model autoregressively predicts `predict_frames` future latents, decodes both sides, and writes **GT | Predicted** GIFs.

Metrics reported in `metrics.json`:

- **1-step MSE** — single-frame prediction quality  
- **copy-prev MSE** — naive baseline (repeat last frame); should be much worse than rollout MSE  
- **rollout MSE** — MSE over the autoregressive prediction window  

---

## Data

Procedural **single-object** clips (`src/tinyworld/procedural.py`):

- **Shapes:** circle, square, triangle  
- **Scenes:** bounce (wall elastic), fall (gravity + floor), projectile (arc)  
- Dark background, thin gray wall border, 8-color palette  
- `motion_scale` (e.g. `1.35` in `tiny_long`) scales velocities and gravity for faster motion  

Test clips are saved to disk once (`data/test_clips*`) with indices **9000+** so they never overlap train (0–999/1999) or val (0–127).

Optional stress-test generator: `procedural_complex` — same single-object physics, curated hard scenes (`--complex` flag when creating test clips).

---

## Setup

```bash
cd tinyworld
bash scripts/setup_env.sh
conda activate tinyworld
```

Or manually:

```bash
conda env create -f environment.yml
conda activate tinyworld
pip install -e .
```

First run downloads `stabilityai/sd-vae-ft-mse` (~335MB).

Preview training data:

```bash
python scripts/export_data_samples.py \
  --config configs/tiny.yaml \
  --output-dir data/sample_train --num-samples 8
```

---

## Configs

| Config | Params | Clip | Rollout | Train clips | Notes |
|--------|--------|------|---------|-------------|-------|
| `configs/tiny.yaml` | ~113M | 8f | 4 ctx + 4 pred | 2000 | Baseline; best short-horizon rollouts |
| `configs/tiny_long.yaml` | ~113M | 24f | 8 ctx + 16 pred | 1000 | Faster motion (`motion_scale: 1.35`); longer horizon |

Shared model: `d_model: 768`, `n_heads: 12`, `n_layers: 12`, `patch_size: 2`, 64×64.

---

## Train

```bash
conda activate tinyworld

# baseline
CONFIG=configs/tiny.yaml OUTPUT=runs/tiny bash scripts/run_train.sh

# 24-frame long horizon
CONFIG=configs/tiny_long.yaml OUTPUT=runs/tiny_long bash scripts/run_train.sh

# or directly
tinyworld-train --config configs/tiny.yaml --output runs/tiny

# smoke test
tinyworld-train --config configs/tiny_long.yaml --output runs/smoke \
  --epochs 2 --batch-size 2
```

Training writes to `runs/<name>/`:

- `config.yaml` — resolved config  
- `best.pt` / `latest.pt` — checkpoints  
- `history.json` — train/val MSE per epoch  
- `loss_curve.png`  

Resume:

```bash
tinyworld-train --config configs/tiny.yaml --output runs/tiny \
  --resume runs/tiny/latest.pt
```

---

## Test clips & evaluate

Create fixed test sets **once** (must match config `clip_length`):

```bash
# 8-frame (for tiny)
tinyworld-create-test-clips \
  --config configs/tiny.yaml \
  --output-dir data/test_clips \
  --export-gifs

# 24-frame (for tiny_long)
tinyworld-create-test-clips \
  --config configs/tiny_long.yaml \
  --output-dir data/test_clips_24f \
  --export-gifs

# harder single-object scenes (optional)
tinyworld-create-test-clips \
  --config configs/tiny.yaml \
  --output-dir data/test_clips_complex \
  --complex --export-gifs
```

Evaluate (MSE + rollout GIFs):

```bash
tinyworld-eval \
  --config configs/tiny.yaml \
  --checkpoint runs/tiny/best.pt \
  --test-dir data/test_clips \
  --output-dir runs/tiny/eval

tinyworld-eval \
  --config configs/tiny_long.yaml \
  --checkpoint runs/tiny_long/best.pt \
  --test-dir data/test_clips_24f \
  --output-dir runs/tiny_long/eval
```

Each `rollout_XX.gif` is **GT (left) | model prediction (right)**.

Single-clip rollout:

```bash
tinyworld-rollout \
  --config configs/tiny.yaml \
  --checkpoint runs/tiny/best.pt \
  --test-dir data/test_clips \
  --clip-id 3 \
  --output runs/tiny/rollout_clip03.gif
```

---

## Example results

**`tiny`** (8f, 4+4 rollout on `data/test_clips`):

| Metric | Value |
|--------|-------|
| 1-step MSE | 0.013 |
| copy-prev MSE | 0.197 |
| rollout MSE | 0.034 |

**`tiny_long`** (24f, 8+16 rollout on `data/test_clips_24f`):

| Metric | Value |
|--------|-------|
| 1-step MSE | 0.014 |
| copy-prev MSE | 0.200 |
| rollout MSE | 0.116 |

1-step quality stays strong; long 16-frame rollouts are harder and error accumulates — expected for autoregressive latent prediction at this scale.

---

## CLI

| Command | Purpose |
|---------|---------|
| `tinyworld-train` | Train with YAML config |
| `tinyworld-eval` | Fixed test set: metrics + rollout GIFs |
| `tinyworld-create-test-clips` | Bake reproducible test clips to disk |
| `tinyworld-rollout` | Ad-hoc or test-clip rollout GIF |

Helper scripts: `scripts/run_train.sh`, `scripts/export_data_samples.py`, `scripts/motion_check.py`, `scripts/diagnose_ckpt.py`.

---

## Project layout

```
tinyworld/
├── configs/           # tiny.yaml, tiny_long.yaml
├── data/              # test clips, sample GIFs (generated)
├── runs/              # checkpoints, eval outputs (gitignored)
├── scripts/           # setup, export, diagnostics
└── src/tinyworld/
    ├── procedural.py      # single-object physics data
    ├── procedural_complex.py  # curated hard test scenes
    ├── vae.py             # frozen SD VAE wrapper
    ├── latent.py          # patch embed / head
    ├── model.py           # ST-transformer + rollout
    ├── train.py           # training loop
    └── eval.py            # evaluation + GIF export
```

---

## Design notes

- **Single object per clip** — multi-object scenes caused motion collapse; simplifying data was the main fix.  
- **Latent space, not pixels** — SD VAE compresses 64×64 into 8×8×4; the transformer operates on patches of that grid.  
- **Always eval with GIFs** — MSE alone misses frozen predictions; side-by-side rollouts show whether motion propagates.  
- **Copy-prev baseline** — if rollout MSE ≈ copy-prev, the model is not learning dynamics.
