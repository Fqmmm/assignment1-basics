#!/usr/bin/env bash
set -euo pipefail

cd /remote-home1/qmfan/assignment1-basics

COMMON=(
    --checkpoint runs/lr-1e-3/checkpoint.pt
    --config runs/lr-1e-3/config.json
    --max-new-tokens 256
    --seed 42
)

PYTHONPATH=. uv run python try/generate.py "${COMMON[@]}" \
    --prompt "Once upon a time, there was a little girl named Lily." \
    --temperature 0.8 \
    --top-p 0.95 \
    --output try/generation_lily_t08.md

PYTHONPATH=. uv run python try/generate.py "${COMMON[@]}" \
    --prompt "Once upon a time" \
    --temperature 0.8 \
    --top-p 0.95 \
    --output try/generation_once_t08.md

PYTHONPATH=. uv run python try/generate.py "${COMMON[@]}" \
    --prompt "Once upon a time, there was a little girl named Lily." \
    --temperature 0.7 \
    --top-p 0.9 \
    --output try/generation_lily_t07.md
