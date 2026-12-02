"""训练 Transformer LM 的完整脚本。

特点：
    - 使用 np.load(..., mmap_mode="r") 读取大规模 token 数据；
    - 支持模型、AdamW、学习率 schedule、梯度裁剪等超参数；
    - 周期打印 train/validation loss 和 perplexity；
    - 超参数写入 config.json，metrics 写入 metrics.jsonl；
    - 支持用户指定 checkpoint 路径和 resume。

示例：
    uv run python -m cs336_basics.train \
        --train-data results/tokenized/tinystories_train.npy \
        --valid-data results/tokenized/tinystories_valid.npy \
        --vocab-size 10000 --total-steps 40000
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.blocks import TransformerLM
from cs336_basics.data import get_batch
from cs336_basics.loss import cross_entropy
from cs336_basics.optimizer import AdamW, cos_lr_schedule, gradient_clipping
from cs336_basics.utils import log_metrics, load_checkpoint, save_checkpoint, write_json

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = REPO_ROOT / "results" / "tokenized" / "tinystories_train.npy"
DEFAULT_VALID = REPO_ROOT / "results" / "tokenized" / "tinystories_valid.npy"


def load_tokens(path: Path):
    """用 memmap 加载 token 数组，避免把整个数据集读进内存。"""
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    return np.memmap(path, dtype=np.uint16, mode="r")


def evaluate(
    model: torch.nn.Module,
    valid_data,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: torch.device,
) -> float:
    """在验证集上随机采样若干 batch，返回平均 loss。"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = get_batch(
                valid_data,
                batch_size,
                context_length,
                str(device),
            )
            logits = model(x)
            loss = cross_entropy(logits, y)
            total_loss += loss.item()

    model.train()
    return total_loss / eval_batches


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="训练 Transformer 语言模型")

    # 数据
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--valid-data", type=Path, default=DEFAULT_VALID)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="tinystories",
        help="实验名称；默认输出目录为 runs/<experiment-name>",
    )
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)

    # 模型
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=None,
                        help="FFN 中间维度；默认 swiglu=1344，silu=4*d_model")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument(
        "--norm",
        choices=("pre_norm", "post_norm", "no_norm"),
        default="pre_norm",
        help="Transformer block 的归一化方式",
    )
    position_group = parser.add_mutually_exclusive_group()
    position_group.add_argument(
        "--use-position-embedding",
        dest="use_position_embedding",
        action="store_true",
        default=True,
        help="使用 RoPE 位置编码（默认）",
    )
    position_group.add_argument(
        "--no-position-embedding",
        dest="use_position_embedding",
        action="store_false",
        help="关闭位置编码（NoPE）",
    )
    parser.add_argument(
        "--ffn",
        choices=("swiglu", "silu"),
        default="swiglu",
        help="FFN 类型：SwiGLU 或无门控 SiLU",
    )

    # 训练
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=40000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=5000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    # AdamW
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)

    # cosine schedule
    parser.add_argument("--warmup-iters", type=int, default=2000)
    parser.add_argument("--cosine-cycle-iters", type=int, default=None)

    return parser


def _config_from_args(args: argparse.Namespace) -> dict:
    """把命令行参数整理成可写入 JSON 的配置。"""
    cosine_iters = (
        args.cosine_cycle_iters
        if args.cosine_cycle_iters is not None
        else args.total_steps
    )

    return {
        "experiment": args.experiment_name,
        "data": {
            "train": str(args.train_data),
            "valid": str(args.valid_data),
        },
        "model": {
            "vocab_size": args.vocab_size,
            "context_length": args.context_length,
            "d_model": args.d_model,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "d_ff": args.d_ff,
            "rope_theta": args.rope_theta,
            "norm": args.norm,
            "use_position_embedding": args.use_position_embedding,
            "ffn": args.ffn,
        },
        "optimizer": {
            "lr": args.lr,
            "min_lr": args.min_lr,
            "betas": list(args.betas),
            "eps": args.eps,
            "weight_decay": args.weight_decay,
        },
        "schedule": {
            "warmup_iters": args.warmup_iters,
            "cosine_cycle_iters": cosine_iters,
        },
        "training": {
            "batch_size": args.batch_size,
            "total_steps": args.total_steps,
            "grad_clip": args.grad_clip,
            "log_interval": args.log_interval,
            "eval_interval": args.eval_interval,
            "eval_batches": args.eval_batches,
            "checkpoint_interval": args.checkpoint_interval,
            "seed": args.seed,
            "device": args.device,
            "checkpoint_path": str(args.checkpoint_path),
            "output_dir": str(args.output_dir),
        },
    }


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """检查超参数和路径，避免训练到一半才发现配置有问题。"""
    if args.d_model % args.num_heads != 0:
        parser.error("d_model 必须能被 num_heads 整除")
    if args.d_ff is None:
        args.d_ff = 4 * args.d_model if args.ffn == "silu" else 1344
    if args.d_ff <= 0:
        parser.error("d_ff 必须为正数")
    if args.context_length <= 0 or args.batch_size <= 0:
        parser.error("batch_size 和 context_length 必须为正数")
    if args.total_steps <= 0:
        parser.error("total_steps 必须为正数")
    if args.eval_batches <= 0:
        parser.error("eval_batches 必须为正数")
    if args.log_interval <= 0 or args.eval_interval <= 0:
        parser.error("log_interval 和 eval_interval 必须为正数")
    if args.checkpoint_interval <= 0:
        parser.error("checkpoint_interval 必须为正数")
    if not args.train_data.is_file():
        parser.error(f"训练数据不存在: {args.train_data}")
    if not args.valid_data.is_file():
        parser.error(f"验证数据不存在: {args.valid_data}")

    cosine_iters = (
        args.cosine_cycle_iters
        if args.cosine_cycle_iters is not None
        else args.total_steps
    )
    if cosine_iters <= args.warmup_iters:
        parser.error("cosine_cycle_iters 必须大于 warmup_iters")


def resolve_paths(args: argparse.Namespace) -> None:
    """未显式指定时，把输出和 checkpoint 都放到 runs/<experiment-name>/ 下。"""
    if args.output_dir is None:
        args.output_dir = REPO_ROOT / "runs" / args.experiment_name
    if args.checkpoint_path is None:
        args.checkpoint_path = args.output_dir / "checkpoint.pt"


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 的随机种子。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(args: argparse.Namespace, device: torch.device) -> TransformerLM:
    """根据配置构建 TransformerLM。"""
    return TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        norm=args.norm,
        use_position_embedding=args.use_position_embedding,
        ffn=args.ffn,
        device=device,
    )


def build_optimizer(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> AdamW:
    """根据配置构建 AdamW。"""
    return AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )


def setup_run(args: argparse.Namespace):
    """准备 device、数据、模型、优化器、配置和可选的 resume。"""
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"

    train_data = load_tokens(args.train_data)
    valid_data = load_tokens(args.valid_data)
    if len(train_data) <= args.context_length:
        raise ValueError("训练数据长度必须大于 context_length")
    if len(valid_data) <= args.context_length:
        raise ValueError("验证数据长度必须大于 context_length")

    model = build_model(args, device)
    optimizer = build_optimizer(model, args)

    config = _config_from_args(args)
    config["model"]["num_parameters"] = sum(
        p.numel() for p in model.parameters()
    )
    config["model"]["trainable_parameters"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    config_path = args.output_dir / "config.json"
    write_json(config_path, config)

    start_step = 0
    if args.resume is not None:
        start_step = load_checkpoint(args.resume, model, optimizer)
        print(f"从 {args.resume} 恢复，起始 step={start_step}")

    print(f"device: {device}")
    print(f"experiment: {args.experiment_name}")
    print(f"参数路径: {config_path}")
    print(f"metrics 路径: {metrics_path}")
    print(f"checkpoint 路径: {args.checkpoint_path}")
    print(
        f"模型参数量: {config['model']['num_parameters']:,} "
        f"(trainable {config['model']['trainable_parameters']:,})"
    )
    print(
        f"batch_size={args.batch_size}, context_length={args.context_length}, "
        f"tokens/step={args.batch_size * args.context_length:,}"
    )

    return model, optimizer, train_data, valid_data, device, metrics_path, start_step


def train_step(
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_data,
    device: torch.device,
    lr: float,
) -> float:
    """执行一次 forward/backward/clip/optimizer step。"""
    for group in optimizer.param_groups:
        group["lr"] = lr

    x, y = get_batch(
        train_data,
        args.batch_size,
        args.context_length,
        str(device),
    )
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = cross_entropy(logits, y)
    loss.backward()
    gradient_clipping(model.parameters(), args.grad_clip)
    optimizer.step()
    return loss.item()


def run_training(
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_data,
    valid_data,
    device: torch.device,
    metrics_path: Path,
    start_step: int,
) -> None:
    """完整训练循环：训练、验证、写 metrics、保存 checkpoint。"""
    cosine_iters = (
        args.cosine_cycle_iters
        if args.cosine_cycle_iters is not None
        else args.total_steps
    )

    model.train()
    running_loss = 0.0
    running_count = 0
    start_time = time.perf_counter()

    for step in range(start_step, args.total_steps):
        lr = cos_lr_schedule(
            step,
            args.lr,
            args.min_lr,
            args.warmup_iters,
            cosine_iters,
        )
        loss_value = train_step(
            args,
            model,
            optimizer,
            train_data,
            device,
            lr,
        )

        completed = step + 1
        running_loss += loss_value
        running_count += 1
        elapsed = time.perf_counter() - start_time
        tokens_seen = completed * args.batch_size * args.context_length

        if completed == 1 or completed % args.log_interval == 0:
            train_loss = running_loss / running_count
            record = {
                "experiment": args.experiment_name,
                "event": "train",
                "step": completed,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "train_loss": train_loss,
                "wall_clock_s": elapsed,
                "elapsed_s": elapsed,
            }
            log_metrics(metrics_path, record)
            print(
                f"step {completed:6d} | "
                f"lr {lr:.3e} | "
                f"train_loss {train_loss:.4f} | "
                f"tokens {tokens_seen:,} | "
                f"{elapsed:.1f}s"
            )
            running_loss = 0.0
            running_count = 0

        if completed % args.eval_interval == 0:
            val_loss = evaluate(
                model,
                valid_data,
                args.batch_size,
                args.context_length,
                args.eval_batches,
                device,
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            wall_clock = time.perf_counter() - start_time
            record = {
                "experiment": args.experiment_name,
                "event": "eval",
                "step": completed,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
                "wall_clock_s": wall_clock,
                "elapsed_s": wall_clock,
            }
            log_metrics(metrics_path, record)
            print(
                f"eval {completed:6d} | "
                f"val_loss {val_loss:.4f} | "
                f"val_ppl {val_ppl:.2f}"
            )

        if completed % args.checkpoint_interval == 0:
            save_checkpoint(
                model,
                optimizer,
                completed,
                args.checkpoint_path,
            )
            print(f"checkpoint saved: {args.checkpoint_path} (step {completed})")

    final_val_loss = evaluate(
        model,
        valid_data,
        args.batch_size,
        args.context_length,
        args.eval_batches,
        device,
    )
    final_record = {
        "experiment": args.experiment_name,
        "event": "final",
        "step": args.total_steps,
        "tokens_seen": args.total_steps * args.batch_size * args.context_length,
        "val_loss": final_val_loss,
        "val_perplexity": math.exp(min(final_val_loss, 20.0)),
        "wall_clock_s": time.perf_counter() - start_time,
        "elapsed_s": time.perf_counter() - start_time,
        "final": True,
    }
    log_metrics(metrics_path, final_record)
    print(
        f"final | val_loss {final_val_loss:.4f} | "
        f"val_ppl {final_record['val_perplexity']:.2f}"
    )

    save_checkpoint(
        model,
        optimizer,
        args.total_steps,
        args.checkpoint_path,
    )
    print(f"final checkpoint: {args.checkpoint_path}")

    summary = {
        "experiment": args.experiment_name,
        "step": args.total_steps,
        "tokens_seen": final_record["tokens_seen"],
        "val_loss": final_val_loss,
        "val_perplexity": final_record["val_perplexity"],
        "wall_clock_s": final_record["wall_clock_s"],
        "checkpoint": str(args.checkpoint_path),
        "config": str(args.output_dir / "config.json"),
        "metrics": str(metrics_path),
    }
    write_json(args.output_dir / "summary.json", summary)


def main() -> None:
    """解析参数、准备训练状态，然后交给 run_training。"""
    parser = build_parser()
    args = parser.parse_args()
    resolve_paths(args)
    validate_args(parser, args)
    set_seed(args.seed)

    (
        model,
        optimizer,
        train_data,
        valid_data,
        device,
        metrics_path,
        start_step,
    ) = setup_run(args)

    run_training(
        args,
        model,
        optimizer,
        train_data,
        valid_data,
        device,
        metrics_path,
        start_step,
    )


if __name__ == "__main__":
    main()
