#!/bin/bash

tinyworld-train --config configs/tiny_complex.yaml --output runs/tiny_complex

tinyworld-eval --config configs/tiny_complex.yaml \
  --checkpoint runs/tiny_complex/best.pt \
  --test-dir data/test_clips_complex \
  --output-dir runs/tiny_complex/eval_complex