"""训练字节级 BPE tokenizer，并保存 vocab 和 merges。

示例：
    uv run python -m cs336_basics.train_bpe \
        data/TinyStories/TinyStoriesV2-GPT4-train.txt \
        --vocab-size 10000

    uv run python -m cs336_basics.train_bpe \
        data/owt/owt_train.txt.gz \
        --vocab-size 32000 --output-dir outputs/owt

输出使用 GPT-2 约定：
    - vocab.json:  {byte_unicode_token: token_id}
    - merges.txt:  每行一个 "token1 token2"，按创建顺序排列
"""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cs336_basics.bpe_trainer import BPETrainer  # noqa: E402


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 使用的 bytes 到可打印 Unicode 字符的可逆映射。"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _token_to_unicode(token: bytes, byte_encoder: dict[int, str]) -> str:
    return "".join(byte_encoder[b] for b in token)


def _materialize_input(
    input_path: Path,
    work_dir: Path,
) -> tuple[Path, Path | None]:
    """返回可读的文本路径；如果是 .gz 文件，先解压到临时文件。"""
    if input_path.suffix.lower() != ".gz":
        return input_path, None

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=f".{input_path.stem}.",
        suffix=".txt",
        dir=work_dir,
        delete=False,
    )
    tmp_path = Path(tmp.name)
    tmp.close()

    print(f"正在解压 {input_path} -> {tmp_path}", file=sys.stderr)
    with gzip.open(input_path, "rb") as src, open(tmp_path, "wb") as dst:
        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)

    return tmp_path, tmp_path


def _output_paths(
    input_path: Path,
    output_dir: Path,
    vocab_size: int,
    prefix: str | None,
) -> tuple[Path, Path]:
    """根据输入文件名和 vocab_size 计算输出文件路径。"""
    stem = input_path.name
    if stem.lower().endswith(".gz"):
        stem = stem[:-3]
    stem = Path(stem).stem
    if prefix:
        stem = prefix

    return (
        output_dir / f"{stem}_vocab_{vocab_size}.json",
        output_dir / f"{stem}_merges_{vocab_size}.txt",
    )



def _save_vocab_and_merges(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: Path,
    merges_path: Path,
) -> None:
    """把 vocab 和 merges 按 GPT-2 格式写入磁盘。"""
    byte_encoder = _bytes_to_unicode()

    vocab_json = {
        _token_to_unicode(token, byte_encoder): token_id
        for token_id, token in sorted(vocab.items())
    }
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_json, f, ensure_ascii=False, indent=2)
        f.write("\n")

    with open(merges_path, "w", encoding="utf-8") as f:
        for token1, token2 in merges:
            f.write(
                f"{_token_to_unicode(token1, byte_encoder)} "
                f"{_token_to_unicode(token2, byte_encoder)}\n"
            )


def _print_summary(
    *,
    input_path: Path,
    vocab_size: int,
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str],
    elapsed: float,
    vocab_path: Path,
    merges_path: Path,
) -> None:
    """打印训练耗时、内存、最长 token 和输出路径。"""
    longest_token = max(vocab.values(), key=len) if vocab else b""
    special_bytes = {token.encode("utf-8") for token in special_tokens}
    non_special_tokens = [
        token for token in vocab.values() if token not in special_bytes
    ]
    longest_non_special = max(non_special_tokens, key=len) if non_special_tokens else b""

    preview = longest_token[:120]
    suffix = "..." if len(longest_token) > len(preview) else ""
    non_special_preview = longest_non_special[:120]
    non_special_suffix = (
        "..." if len(longest_non_special) > len(non_special_preview) else ""
    )
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = peak_rss_kb / 1024
    peak_child_rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_child_rss_mb = peak_child_rss_kb / 1024

    print()
    print("=" * 72)
    print(f"input:        {input_path}")
    print(f"vocab_size:   {vocab_size} (actual {len(vocab)})")
    print(f"special tokens: {special_tokens}")
    print(f"merges:       {len(merges)}")
    print(f"train time:   {elapsed:.2f}s")
    print(f"peak RSS:     {peak_rss_mb:.1f} MB (parent process)")
    print(f"peak child RSS: {peak_child_rss_mb:.1f} MB")
    print(f"longest token: {preview!r}{suffix} ({len(longest_token)} bytes)")
    print(
        f"longest non-special token: {non_special_preview!r}{non_special_suffix} "
        f"({len(longest_non_special)} bytes)"
    )
    print(f"vocab file:   {vocab_path}")
    print(f"merges file:  {merges_path}")
    print("=" * 72)


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="在文本语料上训练字节级 BPE tokenizer。",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="训练语料路径（.txt 或 .txt.gz）。",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
        help="最终词表大小，包含 256 个字节 token 和 special token "
        "（默认 10000；OpenWebText 用 32000）。",
    )
    parser.add_argument(
        "--special-token",
        action="append",
        dest="special_tokens",
        default=None,
        help="要添加的 special token，可重复指定（默认 <|endoftext|>）。",
    )
    parser.add_argument(
        "--no-special-tokens",
        action="store_true",
        help="不添加任何 special token。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="vocab.json 和 merges.txt 的输出目录（默认 outputs）。",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="输出文件名前缀（默认根据输入文件名生成）。",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=0,
        help="预分词进程数：0 表示自动，1 表示串行。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input_path
    if not input_path.is_file():
        parser.error(f"输入文件不存在：{input_path}")
    if args.vocab_size <= 0:
        parser.error("--vocab-size 必须为正数")
    if args.num_processes < 0:
        parser.error("--num-processes 不能为负数")
    if args.no_special_tokens and args.special_tokens:
        parser.error("--no-special-tokens 不能和 --special-token 同时使用")

    if args.no_special_tokens:
        special_tokens: list[str] = []
    elif args.special_tokens is None:
        special_tokens = ["<|endoftext|>"]
    else:
        special_tokens = args.special_tokens

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path, merges_path = _output_paths(
        input_path,
        output_dir,
        args.vocab_size,
        args.prefix,
    )

    print(f"正在训练 BPE tokenizer：{input_path}")
    print(f"vocab_size={args.vocab_size}, special_tokens={special_tokens}")

    start = time.perf_counter()
    train_path, materialized_path = _materialize_input(input_path, output_dir)

    tokenizer = BPETrainer(
        input_path=train_path,
        vocab_size=args.vocab_size,
        special_tokens=special_tokens,
    )
    tokenizer.train(num_processes=args.num_processes or None)
    elapsed = time.perf_counter() - start

    vocab, merges = tokenizer.get_vocab_and_merges()
    _save_vocab_and_merges(vocab, merges, vocab_path, merges_path)
    _print_summary(
        input_path=input_path,
        vocab_size=args.vocab_size,
        vocab=vocab,
        merges=merges,
        special_tokens=special_tokens,
        elapsed=elapsed,
        vocab_path=vocab_path,
        merges_path=merges_path,
    )

    if materialized_path is not None:
        materialized_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

