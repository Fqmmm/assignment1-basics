#!/usr/bin/env bash
# Batch-size sweep at the best current LR (1e-3).
# Fixed token budget keeps runs comparable; steps scale as 1 / batch_size.
set -u

cd /remote-home1/qmfan/assignment1-basics

TOKENS=40960000
CONTEXT=256
LR=1e-3
MIN_LR=1e-4

launch() {
    local batch="$1"
    local steps="$2"
    local warmup="$3"
    local eval_interval="$4"
    local name="bs-${batch}"

    mkdir -p "runs/${name}"
    echo "submit ${name}: batch=${batch}, steps=${steps}, warmup=${warmup}, eval=${eval_interval}"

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
            --batch-size ${batch} \
            --context-length ${CONTEXT} \
            --total-steps ${steps} \
            --warmup-iters ${warmup} \
            --cosine-cycle-iters ${steps} \
            --eval-interval ${eval_interval} \
            --checkpoint-interval ${steps} \
            --lr ${LR} \
            --min-lr ${MIN_LR} \
            --output-dir runs/${name} \
            --checkpoint-path runs/${name}/checkpoint.pt \
            --device cuda" \
        > "runs/${name}/train.log" 2>&1 &

    echo "  pid=$!"
}

for batch in 1 8 16 32 64 128 256; do
    steps=$((TOKENS / (batch * CONTEXT)))
    warmup=$((steps / 20))
    if [ "${warmup}" -lt 1 ]; then
        warmup=1
    fi
    eval_interval=$((steps / 10))
    if [ "${eval_interval}" -lt 1 ]; then
        eval_interval=1
    fi
    launch "${batch}" "${steps}" "${warmup}" "${eval_interval}"
done

echo "all batch-size jobs submitted; waiting for all to finish..."
wait
echo "all batch-size jobs finished"

python3 - <<'PY'
import json
from pathlib import Path

batches = [1, 8, 16, 32, 64, 128, 256]
print("\nBatch-size sweep summary (lr=1e-3, tokens=40,960,000)")
print(f"{'experiment':10s} {'batch':>7s} {'val_loss':>10s} {'val_ppl':>10s} {'hours':>8s}")
for batch in batches:
    name = f"bs-{batch}"
    path = Path("runs") / name / "summary.json"
    if not path.is_file():
        print(f"{name:10s} {batch:7d} {'missing':>10s}")
        continue
    data = json.loads(path.read_text())
    print(
        f"{name:10s} "
        f"{batch:7d} "
        f"{data['val_loss']:10.4f} "
        f"{data['val_perplexity']:10.2f} "
        f"{data['wall_clock_s'] / 3600:8.2f}"
    )
PY
