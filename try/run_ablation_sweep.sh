#!/usr/bin/env bash
# Four architecture ablations, using the best TinyStories LR (1e-3).
set -u

cd /remote-home1/qmfan/assignment1-basics

COMMON=(
    --batch-size 32
    --context-length 256
    --total-steps 40000
    --warmup-iters 2000
    --cosine-cycle-iters 40000
    --log-interval 50
    --eval-interval 1000
    --eval-batches 20
    --checkpoint-interval 5000
    --lr 1e-3
    --min-lr 1e-4
    --betas 0.9 0.95
    --eps 1e-8
    --weight-decay 0.1
    --grad-clip 1.0
    --seed 42
    --d-model 512
    --num-layers 4
    --num-heads 16
    --rope-theta 10000.0
    --device cuda
)

launch() {
    local name="$1"
    shift

    mkdir -p "runs/${name}"
    echo "submit ${name}"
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
            --output-dir runs/${name} \
            --checkpoint-path runs/${name}/checkpoint.pt \
            ${COMMON[*]} $*" \
        > "runs/${name}/train.log" 2>&1 &
    echo "  pid=$!"
}

# 1. Remove RMSNorm from every block and the final norm.
launch "ablate-no-rmsnorm" --norm no_norm --d-ff 1344

# 2. Post-norm: norm after residual branches.
launch "ablate-post-norm" --norm post_norm --d-ff 1344

# 3. NoPE: remove positional embedding / RoPE.
launch "ablate-no-pos" --no-position-embedding --d-ff 1344

# 4. SiLU FFN without gating; d_ff defaults to 4*d_model = 2048.
launch "ablate-silu-ffn" --ffn silu

echo "all ablation jobs submitted; waiting..."
wait
echo "all ablation jobs finished"
