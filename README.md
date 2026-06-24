# TinyWorld

Latent video world model for 16GB Mac:

**Video → frozen SD VAE → latent patches → causal ST-transformer → predict future latents → decode**

## Setup (conda)

```bash
cd tinyworld
bash scripts/setup_env.sh
conda activate tinyworld
```

Or manually:

```bash
conda env create -f environment.yml   # creates env "tinyworld"
conda activate tinyworld
pip install -e .
```

First training run downloads `stabilityai/sd-vae-ft-mse` (~335MB).

## Train

```bash
# recommended wrapper (creates/updates env + trains)
bash scripts/run_train.sh

# custom config / output
CONFIG=configs/small.yaml OUTPUT=runs/small bash scripts/run_train.sh

# or directly after activating env
conda activate tinyworld
tinyworld-train --config configs/tiny.yaml --output runs/tiny

# quick smoke test (2 epochs, small data)
tinyworld-train --config configs/tiny.yaml --output runs/smoke \
  --epochs 2 --batch-size 4
```

## Test & evaluate (fixed 10-clip test set)

Create the test set **once** (disjoint from train indices 0–1999):

```bash
conda activate tinyworld
tinyworld-create-test-clips --config configs/small.yaml --export-gifs
# -> data/test_clips/clip_00.pt ... clip_09.pt + preview GIFs
```

After training, evaluate on all 10 clips (MSE + rollout GIFs):

```bash
tinyworld-eval \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --test-dir data/test_clips
# -> runs/small/eval/metrics.json + rollout_00.gif ... rollout_09.gif
```

Single-clip rollout from fixed test set:

```bash
tinyworld-rollout \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --test-dir data/test_clips \
  --clip-id 3 \
  --output runs/small/rollout_clip03.gif
```

## Rollout (ad-hoc synthetic clip)

```bash
tinyworld-rollout \
  --config configs/tiny.yaml \
  --checkpoint runs/tiny/best.pt \
  --output runs/tiny/rollout.gif
```

## Configs

| File | Model | d_model | layers | batch (64px) |
|------|-------|---------|--------|--------------|
| `configs/tiny.yaml` | ~50M | 512 | 8 | 8 |
| `configs/small.yaml` | ~160M | 768 | 12 | 4 |

Training writes `runs/<name>/config.yaml`, `best.pt`, `latest.pt`, `history.json`, and `loss_curve.png`.

## Architecture

See `src/tinyworld/model.py` — factorized ST-transformer:
spatial attention (within frame) → causal temporal attention → FFN, repeated.

## Resume

```bash
tinyworld-train --config configs/tiny.yaml --output runs/tiny \
  --resume runs/tiny/latest.pt
```
