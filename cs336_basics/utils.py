import json
import os
from pathlib import Path
from typing import IO, BinaryIO

import torch

CKPT_DIR = Path("checkpoints")
CKPT_PATH = CKPT_DIR / "checkpoint.pt"


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """保存模型、优化器和 iteration 到一个 checkpoint。"""
    obj = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }

    # out 既可能是路径，也可能是已经打开的文件对象。
    if isinstance(out, (str, os.PathLike)):
        Path(out).parent.mkdir(parents=True, exist_ok=True)

    torch.save(obj, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """从 checkpoint 恢复模型和优化器，并返回保存的 iteration。"""
    obj = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(obj["model"])
    optimizer.load_state_dict(obj["optimizer"])
    return obj["iteration"]


def write_json(path: Path, obj: dict) -> None:
    """把 dict 写入 JSON 文件，并自动创建父目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def log_metrics(path: Path, obj: dict) -> None:
    """向 JSONL metrics 文件追加一条记录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
