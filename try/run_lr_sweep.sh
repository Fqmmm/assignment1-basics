#!/usr/bin/env bash
# 并行提交 TinyStories 的 learning-rate sweep。
set -u

cd /remote-home1/qmfan/assignment1-basics

launch() {
    local name="$1"
    local lr="$2"
    local min_lr="$3"

    mkdir -p "runs/${name}"
    echo "submit ${name}: lr=${lr}, min_lr=${min_lr}, log=runs/${name}/train.log"

    srun \
        --partition=fnlp-a800 \
        --gres=gpu:1 \
        --cpus-per-task=8 \
        --mem=32G \
        --time=03:00:00 \
        --job-name="${name}" \
        bash -lc "cd /remote-home1/qmfan/assignment1-basics && \
            uv run python -u -m cs336_basics.train \
            --experiment-name ${name} \
            --lr ${lr} \
            --min-lr ${min_lr} \
            --output-dir runs/${name} \
            --checkpoint-path runs/${name}/checkpoint.pt \
            --device cuda" \
        > "runs/${name}/train.log" 2>&1 &

    echo "  pid=$!"
}

launch lr-1e-4 1e-4 1e-5
launch lr-3e-4 3e-4 3e-5
launch lr-1e-3 1e-3 1e-4
launch lr-3e-3 3e-3 3e-4
launch lr-1e-2 1e-2 1e-3

echo "all jobs submitted; waiting for all to finish..."
wait
echo "all sweep jobs finished"

python3 - <<'PY'
import json
from pathlib import Path

names = [
    "baseline",
    "lr-1e-4",
    "lr-3e-4",
    "lr-1e-3",
    "lr-3e-3",
    "lr-1e-2",
]
print("\nLearning-rate sweep summary")
print(f"{'experiment':12s} {'val_loss':>10s} {'val_ppl':>10s} {'hours':>8s}")
for name in names:
    path = Path("runs") / name / "summary.json"
    if not path.is_file():
        print(f"{name:12s} {'missing':>10s}")
        continue
    data = json.loads(path.read_text())
    print(
        f"{name:12s} "
        f"{data['val_loss']:10.4f} "
        f"{data['val_perplexity']:10.2f} "
        f"{data['wall_clock_s'] / 3600:8.2f}"
    )
PY
