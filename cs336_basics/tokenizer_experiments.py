"""Tokenizer experiments for Problem 2.7.

子命令：
    sample      抽样文档并计算压缩比
    throughput  估算编码吞吐和 Pile 825GB 的编码时间
    encode      把 train/valid 编码成 NumPy uint16 数组

示例：
    uv run python -m cs336_basics.tokenizer_experiments sample
    uv run python -m cs336_basics.tokenizer_experiments throughput
    uv run python -m cs336_basics.tokenizer_experiments encode --dataset tinystories
    uv run python -m cs336_basics.tokenizer_experiments encode --dataset owt
"""

from __future__ import annotations

import argparse
import gzip
import random
import time
from array import array
from pathlib import Path
from typing import Iterator

import numpy

from cs336_basics.bpe_tokenizer import BPETokenizer
from cs336_basics.utils import write_json

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"

TINYSTORIES_TRAIN = DATA_DIR / "TinyStories" / "TinyStoriesV2-GPT4-train.txt"
TINYSTORIES_VALID = DATA_DIR / "TinyStories" / "TinyStoriesV2-GPT4-valid.txt"
OWT_TRAIN = DATA_DIR / "owt" / "owt_train.txt.gz"
OWT_VALID = DATA_DIR / "owt" / "owt_valid.txt.gz"

TINYSTORIES_VOCAB = (
    OUTPUT_DIR / "tinystories" / "TinyStoriesV2-GPT4-train_vocab_10000.json"
)
TINYSTORIES_MERGES = (
    OUTPUT_DIR / "tinystories" / "TinyStoriesV2-GPT4-train_merges_10000.txt"
)
OWT_VOCAB = OUTPUT_DIR / "owt" / "owt_train_vocab_32000.json"
OWT_MERGES = OUTPUT_DIR / "owt" / "owt_train_merges_32000.txt"

DOC_DELIMITER = "<|endoftext|>"
PILE_BYTES = 825 * 10**9


def _open_text(path: Path):
    """按文本模式打开普通文件或 gzip 文件。"""
    path = Path(path)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _iter_documents(path: Path) -> Iterator[str]:
    """流式按 <|endoftext|> 切分文档，不把整个文件读入内存。"""
    buffer = ""
    with _open_text(path) as f:
        for line in f:
            buffer += line
            while DOC_DELIMITER in buffer:
                doc, buffer = buffer.split(DOC_DELIMITER, 1)
                if doc.strip():
                    yield doc

    if buffer.strip():
        yield buffer


def _sample_documents(path: Path, n: int, seed: int) -> list[str]:
    """用 reservoir sampling 均匀抽样 n 个文档。"""
    rng = random.Random(seed)
    reservoir: list[str] = []
    total = 0

    for doc in _iter_documents(path):
        total += 1
        if len(reservoir) < n:
            reservoir.append(doc)
        else:
            index = rng.randrange(total)
            if index < n:
                reservoir[index] = doc

    if not reservoir:
        raise ValueError(f"没有从 {path} 中找到文档")
    return reservoir


def _load_tokenizer(
    vocab_path: Path,
    merges_path: Path,
    special_token: str,
) -> BPETokenizer:
    """从 train_bpe.py 输出的文件加载 tokenizer。"""
    return BPETokenizer.from_files(
        str(vocab_path),
        str(merges_path),
        [special_token] if special_token else [],
    )


def _compression_stats(
    tokenizer: BPETokenizer,
    documents: list[str],
) -> dict:
    """计算一组文档的 bytes/token 压缩比。"""
    total_bytes = 0
    total_tokens = 0
    details = []

    for doc in documents:
        n_bytes = len(doc.encode("utf-8"))
        ids = tokenizer.encode(doc)
        n_tokens = len(ids)
        total_bytes += n_bytes
        total_tokens += n_tokens
        details.append({"bytes": n_bytes, "tokens": n_tokens})

    ratio = total_bytes / total_tokens if total_tokens else 0.0
    return {
        "documents": len(documents),
        "bytes": total_bytes,
        "tokens": total_tokens,
        "bytes_per_token": ratio,
        "details": details,
    }


def _print_stats(name: str, stats: dict) -> None:
    print(
        f"{name:32s} "
        f"bytes={stats['bytes']:>12,d} "
        f"tokens={stats['tokens']:>12,d} "
        f"bytes/token={stats['bytes_per_token']:.4f}"
    )


def _read_prefix_text(path: Path, max_bytes: int) -> str:
    """读取文件开头约 max_bytes 个字节对应的文本。"""
    parts: list[str] = []
    total = 0
    with _open_text(path) as f:
        while total < max_bytes:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            parts.append(chunk)
            total += len(chunk.encode("utf-8"))
    return "".join(parts)


def _throughput(tokenizer: BPETokenizer, text: str) -> dict:
    """测量 encode 的吞吐。"""
    n_bytes = len(text.encode("utf-8"))
    start = time.perf_counter()
    ids = tokenizer.encode(text)
    elapsed = time.perf_counter() - start

    bytes_per_second = n_bytes / elapsed if elapsed else 0.0
    pile_seconds = PILE_BYTES / bytes_per_second if bytes_per_second else float("inf")
    return {
        "bytes": n_bytes,
        "tokens": len(ids),
        "seconds": elapsed,
        "bytes_per_second": bytes_per_second,
        "pile_seconds": pile_seconds,
        "pile_hours": pile_seconds / 3600,
    }


def _encode_to_npy(
    tokenizer: BPETokenizer,
    input_path: Path,
    output_path: Path,
) -> dict:
    """流式编码一个文件，并保存为 NumPy uint16 数组。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if array("H").itemsize != 2:
        raise RuntimeError("当前平台的 unsigned short 不是 2 字节")

    start = time.perf_counter()
    with _open_text(input_path) as f:
        ids = array("H", tokenizer.encode_iterable(f))
    elapsed = time.perf_counter() - start

    np_ids = numpy.frombuffer(ids, dtype=numpy.uint16)
    numpy.save(output_path, np_ids)

    return {
        "input": str(input_path),
        "output": str(output_path),
        "tokens": int(np_ids.size),
        "dtype": str(np_ids.dtype),
        "seconds": elapsed,
        "npy_bytes": output_path.stat().st_size,
    }


def _print_encode_stats(name: str, stats: dict) -> None:
    print(
        f"{name:16s} tokens={stats['tokens']:>15,d} "
        f"time={stats['seconds']:9.2f}s "
        f"output={stats['output']}"
    )


def _run_sample(args: argparse.Namespace) -> None:
    ts_tokenizer = _load_tokenizer(
        args.tinystories_vocab,
        args.tinystories_merges,
        args.special_token,
    )
    owt_tokenizer = _load_tokenizer(
        args.owt_vocab,
        args.owt_merges,
        args.special_token,
    )

    print(f"抽样 TinyStories: {args.tinystories_file}")
    ts_docs = _sample_documents(args.tinystories_file, args.num_docs, args.seed)
    print(f"抽样 OpenWebText: {args.owt_file}")
    owt_docs = _sample_documents(args.owt_file, args.num_docs, args.seed)

    ts_stats = _compression_stats(ts_tokenizer, ts_docs)
    owt_stats = _compression_stats(owt_tokenizer, owt_docs)
    owt_with_ts = _compression_stats(ts_tokenizer, owt_docs)

    print()
    print("压缩比（bytes/token，越大表示每个 token 压缩的字节越多）：")
    _print_stats("TinyStories 10K", ts_stats)
    _print_stats("OpenWebText 32K", owt_stats)
    _print_stats("OpenWebText with TinyStories 10K", owt_with_ts)

    result = {
        "num_documents": args.num_docs,
        "seed": args.seed,
        "tinystories_10k": ts_stats,
        "owt_32k": owt_stats,
        "owt_with_tinystories_10k": owt_with_ts,
    }
    write_json(args.output, result)
    print(f"\n结果已写入: {args.output}")


def _run_throughput(args: argparse.Namespace) -> None:
    ts_tokenizer = _load_tokenizer(
        args.tinystories_vocab,
        args.tinystories_merges,
        args.special_token,
    )
    owt_tokenizer = _load_tokenizer(
        args.owt_vocab,
        args.owt_merges,
        args.special_token,
    )

    ts_text = _read_prefix_text(args.tinystories_file, args.max_bytes)
    owt_text = _read_prefix_text(args.owt_file, args.max_bytes)

    ts_stats = _throughput(ts_tokenizer, ts_text)
    owt_stats = _throughput(owt_tokenizer, owt_text)

    print("编码吞吐（Pile 按 825 GB 估算）：")
    _print_throughput("TinyStories 10K", ts_stats)
    _print_throughput("OpenWebText 32K", owt_stats)

    write_json(
        args.output,
        {
            "tinystories_10k": ts_stats,
            "owt_32k": owt_stats,
            "pile_bytes": PILE_BYTES,
        },
    )
    print(f"\n结果已写入: {args.output}")


def _print_throughput(name: str, stats: dict) -> None:
    print(
        f"{name:32s} "
        f"bytes={stats['bytes']:>12,d} "
        f"tokens={stats['tokens']:>12,d} "
        f"speed={stats['bytes_per_second'] / 1024**2:7.2f} MiB/s "
        f"Pile={stats['pile_hours']:.2f} h"
    )


def _run_encode(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.dataset in ("all", "tinystories"):
        tokenizer = _load_tokenizer(
            args.tinystories_vocab,
            args.tinystories_merges,
            args.special_token,
        )
        ts_train = _encode_to_npy(
            tokenizer,
            args.tinystories_train,
            output_dir / "tinystories_train.npy",
        )
        ts_valid = _encode_to_npy(
            tokenizer,
            args.tinystories_valid,
            output_dir / "tinystories_valid.npy",
        )
        results["tinystories_train"] = ts_train
        results["tinystories_valid"] = ts_valid
        _print_encode_stats("TinyStories train", ts_train)
        _print_encode_stats("TinyStories valid", ts_valid)

    if args.dataset in ("all", "owt"):
        tokenizer = _load_tokenizer(
            args.owt_vocab,
            args.owt_merges,
            args.special_token,
        )
        owt_train = _encode_to_npy(
            tokenizer,
            args.owt_train,
            output_dir / "owt_train.npy",
        )
        owt_valid = _encode_to_npy(
            tokenizer,
            args.owt_valid,
            output_dir / "owt_valid.npy",
        )
        results["owt_train"] = owt_train
        results["owt_valid"] = owt_valid
        _print_encode_stats("OpenWebText train", owt_train)
        _print_encode_stats("OpenWebText valid", owt_valid)

    metadata_path = output_dir / "encode_metadata.json"
    write_json(metadata_path, results)
    print(f"\n元数据已写入: {metadata_path}")


def _add_tokenizer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tinystories-vocab", type=Path, default=TINYSTORIES_VOCAB)
    parser.add_argument("--tinystories-merges", type=Path, default=TINYSTORIES_MERGES)
    parser.add_argument("--owt-vocab", type=Path, default=OWT_VOCAB)
    parser.add_argument("--owt-merges", type=Path, default=OWT_MERGES)
    parser.add_argument(
        "--special-token",
        type=str,
        default=DOC_DELIMITER,
        help="special token；传空字符串表示不添加",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Problem 2.7 tokenizer 实验")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("sample", help="抽样并计算压缩比")
    _add_tokenizer_args(sample)
    sample.add_argument("--tinystories-file", type=Path, default=TINYSTORIES_VALID)
    sample.add_argument("--owt-file", type=Path, default=OWT_VALID)
    sample.add_argument("--num-docs", type=int, default=10)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "tokenizer_experiments.json",
    )
    sample.set_defaults(func=_run_sample)

    throughput = subparsers.add_parser("throughput", help="估算吞吐")
    _add_tokenizer_args(throughput)
    throughput.add_argument("--tinystories-file", type=Path, default=TINYSTORIES_VALID)
    throughput.add_argument("--owt-file", type=Path, default=OWT_VALID)
    throughput.add_argument("--max-bytes", type=int, default=16 * 1024 * 1024)
    throughput.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "throughput.json",
    )
    throughput.set_defaults(func=_run_throughput)

    encode = subparsers.add_parser("encode", help="编码成 uint16 .npy")
    _add_tokenizer_args(encode)
    encode.add_argument("--dataset", choices=["all", "tinystories", "owt"], default="all")
    encode.add_argument("--tinystories-train", type=Path, default=TINYSTORIES_TRAIN)
    encode.add_argument("--tinystories-valid", type=Path, default=TINYSTORIES_VALID)
    encode.add_argument("--owt-train", type=Path, default=OWT_TRAIN)
    encode.add_argument("--owt-valid", type=Path, default=OWT_VALID)
    encode.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "tokenized",
    )
    encode.set_defaults(func=_run_encode)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

