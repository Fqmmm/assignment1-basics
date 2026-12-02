# CS336 Assignment 1 Experiment Log

## 1. Environment

- GPU / CPU: NVIDIA A800 80GB（训练）；CPU 用于 BPE 训练/数据编码
- PyTorch: 2.11.0+cu130
- CUDA: 13.0（A800 驱动兼容）
- Dataset tokenizer: TinyStories 10K；OpenWebText 32K
- Tokenized data: `results/tokenized/tinystories_{train,valid}.npy`；`results/tokenized/owt_{train,valid}.npy`
- Training script: `cs336_basics/train.py`
- Metrics format: 每次运行保存 `config.json`、`metrics.jsonl`、`summary.json`

每次运行的目录示例：

```text
runs/<experiment-name>/
  config.json
  metrics.jsonl
  summary.json
  checkpoint.pt
```

`metrics.jsonl` 中每条记录都包含：

```text
experiment, event, step, tokens_seen, lr, wall_clock_s, loss/val_loss
```

---

## 2. Base model configuration

| 参数 | 值 |
|---|---|
| vocab_size | 10000 |
| context_length | 256 |
| d_model | 512 |
| num_layers | 4 |
| num_heads | 16 |
| d_ff | 1344 |
| rope_theta | 10000 |
| batch_size | 32 |
| total_steps | 40000 |
| tokens processed | 327,680,000 |

基础学习率配置：

| 参数 | 值 |
|---|---|
| max lr | 1e-3 |
| min lr | 1e-4 |
| warmup iters | 2000 |
| cosine cycle iters | 40000 |
| betas | (0.9, 0.95) |
| eps | 1e-8 |
| weight decay | 0.1 |
| grad clip | 1.0 |

---

## 3. Learning-rate sweep

固定其他超参数，只改变 max learning rate。

| Experiment | max lr | final train loss | final val loss | val ppl | wall-clock | notes |
|---|---|---|---|---|---|---|
| lr-1e-4 | 1e-4 | 1.6183 | 1.6275 | 5.09 | 0.67 h | 欠拟合 |
| lr-3e-4 | 3e-4 | 1.4508 | 1.4614 | 4.31 | 0.66 h | |
| lr-6e-4 | 6e-4 | 1.4030 | 1.4158 | 4.12 | 0.66 h | baseline |
| lr-1e-3 | 1e-3 | 1.3833 | 1.3955 | 4.04 | 0.66 h | 最好 |
| lr-3e-3 | 3e-3 | 1.3992 | 1.4082 | 4.09 | 0.66 h | |
| lr-1e-2 | 1e-2 | 1.4995 | 1.5083 | 4.52 | 0.66 h | 未发散但明显变差 |

观察：

- `lr=1e-4` 明显欠拟合，`1e-3` final val loss 最低。
- `3e-3` 接近最好但略差；`1e-2` 仍稳定但明显变差。
- 本次 sweep 未出现 divergence；因此没有真正找到 stability edge，不能把最佳点描述成“刚好在发散边缘”。

命令示例：

```bash
uv run python -m cs336_basics.train \
  --experiment-name lr-6e-4 \
  --lr 6e-4 \
  --output-dir runs/lr-6e-4 \
  --checkpoint-path runs/lr-6e-4/checkpoint.pt
```

---

## 4. Batch-size / schedule experiments

| Experiment | batch size | total steps | tokens | max lr | final val loss | wall-clock | notes |
|---|---|---|---|---|---|---|---|
| bs-1 | 1 | 160,000 | 40,960,000 | 1e-3 | 2.2440 | 2.62 h | 很小的 batch，step 数最多，吞吐最低 |
| bs-8 | 8 | 20,000 | 40,960,000 | 1e-3 | 1.7621 | 0.31 h |  |
| bs-16 | 16 | 10,000 | 40,960,000 | 1e-3 | 1.7141 | 0.17 h |  |
| bs-32 | 32 | 5,000 | 40,960,000 | 1e-3 | 1.6904 | 0.08 h | 本组最好 |
| bs-64 | 64 | 2,500 | 40,960,000 | 1e-3 | 1.7134 | 0.07 h |  |
| bs-128 | 128 | 1,250 | 40,960,000 | 1e-3 | 1.7784 | 0.07 h |  |
| bs-256 | 256 | 625 | 40,960,000 | 1e-3 | 1.9157 | 0.07 h | 最大 batch，固定 token 预算下 step 数最少 |

观察：

- 小 batch 每步处理 token 少，wall-clock 明显更长；增大 batch 后 GPU 利用率和吞吐提高。
- 在本组设置中 `bs-32` 的 val loss 最低；继续增大到 64/128/256 后，固定 token 预算下更新次数减少，最终 loss 变差。
- 本轮所有 batch size 都沿用了 `lr = 1e-3`；更大 batch 可能需要重新调大学习率，但本次为了控制变量没有调整。

---

## 5. Architecture ablations

所有实验使用 `lr=1e-3`、`min_lr=1e-4`、batch 32、context 256、40K steps、warmup 2K、cosine 40K、seed 42。`summary.json` 的 final loss 是训练结束后重新随机采样 20 个 validation batch 的结果；`best periodic` 和 `last periodic` 来自训练中的每 1K step 验证。

| Experiment | change | final val loss | final val ppl | best periodic val | last periodic val | wall-clock | notes |
|---|---|---|---|---|---|---|---|
| base (`lr-1e-3`) | pre-norm + RoPE + SwiGLU | 1.3955 | 4.04 | 1.3867 @ 38K | 1.4161 @ 40K | 0.66 h | baseline |
| no-rmsnorm | 去掉 block 内和最终 RMSNorm | 1.4221 | 4.15 | 1.4153 @ 38K | 1.4413 @ 40K | 0.58 h | 22,691,840 params；能稳定训练，但 final 变差 |
| post-norm | 改为 post-norm | 1.4057 | 4.08 | 1.3989 @ 38K | 1.4245 @ 40K | 0.66 h | 22,696,448 params；接近 baseline |
| no-pos | 去掉 RoPE（NoPE） | 1.4555 | 4.29 | 1.4502 @ 38K | 1.4761 @ 40K | 0.60 h | 22,696,448 params；退化最明显 |
| silu-ffn | SwiGLU 换成无门控 SiLU | 1.4119 | 4.10 | 1.4002 @ 38K | 1.4290 @ 40K | 0.63 h | 22,827,520 params；`d_ff=4*d_model=2048`，接近匹配参数量 |

观察：

- `no-pos` 的退化最大，final val loss 比 baseline 高约 0.060；在这个小模型和 40K steps 设置下，NoPE 没有补回 RoPE 带来的位置信息。
- 去掉 RMSNorm 后训练仍然稳定，没有出现 NaN 或明显发散，但 final val loss 比 baseline 高约 0.027；说明 RMSNorm 主要影响优化质量，而不是本设置下“能不能训练”。
- post-norm 比 pre-norm 略差（final 高约 0.010），但差距接近 validation 采样噪声；它没有明显崩坏。
- 无门控 SiLU FFN 比 SwiGLU 略差（final 高约 0.016），说明在参数量大致匹配时，SwiGLU 的 gate 仍有一点收益，但优势不大。
- final eval 与 step 40000 periodic eval 相差约 0.01–0.03，因此小于约 0.02 的差异不应单独作为强结论；若做更严格比较，应固定 validation batch 或报告多次评估均值。
- 从 wall-clock 看，去掉 RoPE 或 RMSNorm 会略快，但最终 loss 的收益不足以抵消性能下降。

---

## 6. Tokenizer experiments

来自 `results/tokenizer_experiments.json`：

| Tokenizer | Sample bytes/token |
|---|---|
| TinyStories 10K | 3.9933 |
| OpenWebText 32K | 4.2250 |
| OpenWebText with TinyStories 10K | 3.1054 |

观察：

- TinyStories tokenizer 在 OWT 上压缩率下降，说明跨领域适配变差。
- 更大的 OWT 32K 词表对 OWT 更合适。

---

## 7. Final run

OpenWebText 使用 32K BPE，模型结构参数与 TinyStories 相同，但词表从 10K 增加到 32K，因此参数量为 45,224,448。所有 OWT 候选都训练 40K steps、warmup 2K、cosine 40K、seed 42。

| Experiment | lr | batch | tokens | final val loss | final val ppl | best periodic val | wall-clock |
|---|---|---|---|---|---|---|---|
| `owt-lr3e-4-bs32` | 3e-4 | 32 | 327.68M | 4.2417 | 69.53 | 4.2507 @ 39K | 0.92 h |
| `owt-lr1e-3-bs32` | 1e-3 | 32 | 327.68M | 4.1192 | 61.51 | 4.1345 @ 39K | 0.82 h |
| `owt-lr3e-3-bs32` | 3e-3 | 32 | 327.68M | 4.1312 | 62.25 | 4.1473 @ 39K | 0.82 h |
| `owt-lr1e-3-bs64` | 1e-3 | 64 | 655.36M | **3.9410** | **51.47** | 3.9401 @ 40K | 1.54 h |

结论：

- 在 batch 32 下，`lr=1e-3` 最好；`3e-3` 略差但没有发散，`3e-4` 明显欠拟合。
- `lr=1e-3 + batch 64` 的 final loss 最低，但它每步处理 2 倍 token，40K steps 实际使用了 655.36M tokens，因此它更像是“更多计算量”的 run，而不是同等计算预算下的公平比较。
- 如果严格保持与 TinyStories 相同的 327.68M tokens / 训练预算，应选 `owt-lr1e-3-bs32`；如果只要求相同 40K iterations 并允许重新调 batch，则选 `owt-lr1e-3-bs64`。
- OWT 的 loss（约 3.94–4.24）远高于 TinyStories（约 1.40），但两者词表不同（10K vs 32K），per-token loss 不能直接横向比较；OWT 是更难、更嘈杂的网页文本，且 22.7M 参数模型容量有限。
- 所有 OWT 候选都稳定训练，没有出现 NaN 或明显发散。
