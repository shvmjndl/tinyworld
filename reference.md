# TinyWorld — Reference

Personal cheat sheet for the latent video world model project.

**Pipeline:** Video → frozen SD VAE → latent patches → causal ST-transformer → predict future latents → decode

---

## Environment

```bash
cd ~/Desktop/shivam/tinyworld
bash scripts/setup_env.sh          # create/update conda env
conda activate tinyworld
pip install -e .                   # after code changes
```

---

## Configs

| File | Params | d_model | layers | batch | epochs | Use |
|------|--------|---------|--------|-------|--------|-----|
| `configs/smoke.yaml` | ~34M | 512 | 8 | 4 | 2 | Quick sanity check |
| `configs/tiny.yaml` | ~50M | 512 | 8 | 8 | 20 | Default small model |
| `configs/small_256.yaml` | ~113M | 768 | 12 | 2 | 16f @ **256px** PushT |

All configs use frozen VAE. `small_256` uses **PushT** contact physics + `patch_size: 4`.

---

## Train @ 256px PushT (LinkedIn demo)

```bash
pip install -e ".[pusht]"

tinyworld-create-test-clips --config configs/small_256.yaml \
  --output-dir data/test_clips_256 --export-gifs

CONFIG=configs/small_256.yaml OUTPUT=runs/small_256 bash scripts/run_train.sh

tinyworld-eval --config configs/small_256.yaml \
  --checkpoint runs/small_256/best.pt \
  --test-dir data/test_clips_256 \
  --output-dir runs/small_256/eval
```

---

## Train @ 64px

```bash
conda activate tinyworld

# ~113M model (recommended)
CONFIG=configs/small.yaml OUTPUT=runs/small bash scripts/run_train.sh

# or directly
tinyworld-train --config configs/small.yaml --output runs/small

# overrides
tinyworld-train --config configs/small.yaml --output runs/small \
  --epochs 30 --batch-size 4

# resume from last epoch before crash
tinyworld-train --config configs/small.yaml --output runs/small \
  --resume runs/small/latest.pt
```

### Training outputs (`runs/<name>/`)

| File | Description |
|------|-------------|
| `config.yaml` | Resolved config copy |
| `best.pt` | Best checkpoint (lowest val MSE) |
| `latest.pt` | Most recent epoch (for resume) |
| `history.json` | Per-epoch train/val MSE + LR |
| `loss_curve.png` | Loss + LR plot (updated each epoch) |

---

## Test set (fixed 10 clips)

Create once — indices 9000–9009, disjoint from train (0–1999):

```bash
tinyworld-create-test-clips --config configs/small.yaml --export-gifs
# -> data/test_clips/clip_00.pt ... clip_09.pt
# -> data/test_clips/clip_00.gif ... (previews)
```

---

## Evaluate (all 10 test clips)

```bash
tinyworld-eval \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --test-dir data/test_clips
# -> runs/small/eval/metrics.json
# -> runs/small/eval/rollout_00.gif ... rollout_09.gif
```

Metrics:
- **1-step MSE** — teacher forcing (easier)
- **rollout MSE** — autoregressive from 4 context frames (harder, real test)

---

## Rollout (single clip GIF)

```bash
# fixed test clip (recommended)
tinyworld-rollout \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --test-dir data/test_clips \
  --clip-id 3 \
  --output runs/small/rollout_clip03.gif

# ad-hoc synthetic clip
tinyworld-rollout \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --output runs/small/rollout.gif \
  --seed 123
```

GIF layout: **left = ground truth**, **right = model prediction**.

---

## Preview training data

```bash
python scripts/export_data_samples.py \
  --config configs/small.yaml \
  --output-dir runs/data_samples \
  --num-samples 5 \
  --seed 0
```

---

## CLI commands

| Command | Purpose |
|---------|---------|
| `tinyworld-train` | Train dynamics model |
| `tinyworld-eval` | Evaluate on fixed test clips |
| `tinyworld-rollout` | Single-clip rollout GIF |
| `tinyworld-create-test-clips` | Build fixed test set |

---

## Project layout

```
tinyworld/
  configs/           # tiny, small, smoke yaml
  data/test_clips/   # fixed 10-clip test set
  scripts/
    run_train.sh     # train wrapper
    setup_env.sh     # conda setup
  src/tinyworld/
    vae.py           # frozen SD VAE
    model.py         # ST-transformer
    dataset.py       # synthetic bouncing shapes
    train.py         # training loop
    eval.py          # test-set evaluation
    rollout.py       # single rollout
    metrics.py       # history.json + plots
    testclips.py     # fixed test clip I/O
  runs/              # checkpoints, plots, eval outputs
```

---

## Architecture (ST-transformer)

Per block, on tokens `[B, T, N, D]`:

1. **Spatial attention** — patches within each frame
2. **Causal temporal attention** — same patch across time (past only)
3. **FFN**

- Latent grid: 8×8 (64px / VAE 8× downsample)
- Patch size: 2×2 → 16 tokens/frame
- Loss: MSE on next-frame latent
- Rollout: autoregressive latent prediction → VAE decode

---

## Typical workflow

```bash
conda activate tinyworld
pip install -e .

# 1. create test clips (once)
tinyworld-create-test-clips --config configs/small.yaml --export-gifs

# 2. train
CONFIG=configs/small.yaml OUTPUT=runs/small bash scripts/run_train.sh

# 3. check metrics
open runs/small/loss_curve.png
cat runs/small/history.json

# 4. evaluate
tinyworld-eval \
  --config configs/small.yaml \
  --checkpoint runs/small/best.pt \
  --test-dir data/test_clips

# 5. inspect rollouts
open runs/small/eval/rollout_00.gif
```

---

## Notes

- Always match `--config` to the config used for training when loading checkpoints.
- First run downloads VAE weights (~335MB) from Hugging Face.
- Device auto-selects **MPS** on Apple Silicon.
- LR is constant (no scheduler yet); still logged in `history.json`.
