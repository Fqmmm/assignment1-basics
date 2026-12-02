#!/usr/bin/env bash
# OpenWebText main-experiment hyperparameter candidates.
# Same architecture and 40K iterations as TinyStories; OWT uses 32K BPE.
set -u

cd /remote-home1/qmfan/assignment1-basics

COMMON=(
    --train-data results/tokenized/owt_train.npy
    --valid-data results/tokenized/owt_valid.npy
    --vocab-size 32000
    --context-length 256
    --total-steps 40000
    --warmup-iters 2000
    --cosine-cycle-iters 40000
    --batch-size 32
    --log-interval 50
    --eval-interval 1000
    --eval-batches 20
    --checkpoint-interval 5000
    --betas 0.9 0.95
    --eps 1e-8
    --weight-decay 0.1
    --grad-clip 1.0
    --seed 42
    --d-model 512
    --num-layers 4
    --num-heads 16
    --d-ff 1344
    --rope-theta 10000.0
    --device cuda
)

launch() {
    local name="$1"
    local lr="$2"
    local batch="$3"

    mkdir -p "runs/${name}"
    echo "submit ${name}: lr=${lr}, batch=${batch}"
    srun \
        --partition=fnlp-a800 \
        --gres=gpu:1 \
        --cpus-per-task=8 \
        --mem=32G \
        --time=04:00:00 \
        --job-name="${name}" \
        bash -lc "cd /remote-home1/qmfan/assignment1-basics && \
            uv run python -u -m cs336_basics.train \
            --experiment-name ${name} \
            --output-dir runs/${name} \
            --checkpoint-path runs/${name}/checkpoint.pt \
            ${COMMON[*]} \
            --lr ${lr} \
            --min-lr $(python3 -c "print(float('${lr}') / 10)") \
            --batch-size ${batch}" \
        > "runs/${name}/train.log" 2>&1 &
    echo "  pid=$!"
}

# Three learning-rate candidates at the base batch size.
launch "owt-lr3e-4-bs32" 3e-4 32
launch "owt-lr1e-3-bs32" 1e-3 32
launch "owt-lr3e-3-bs32" 3e-3 32

# One larger-batch candidate at the current default learning rate.
launch "owt-lr1e-3-bs64" 1e-3 64

echo "all OWT candidates submitted; waiting..."
wait
echo "all OWT candidates finished"
