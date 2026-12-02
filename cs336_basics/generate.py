"""从训练好的 TinyStories LM 生成文本。

用法示例：
    uv run python -m cs336_basics.generate \
        --checkpoint runs/lr-1e-3/checkpoint.pt \
        --config runs/lr-1e-3/config.json \
        --prompt "Once upon a time, there was a little girl named Lily." \
        --max-new-tokens 256 --temperature 0.8 --top-p 0.95
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cs336_basics.bpe_tokenizer import BPETokenizer
from cs336_basics.blocks import TransformerLM
from cs336_basics.decoding import generate

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VOCAB = (
    REPO_ROOT
    / "outputs"
    / "tinystories"
    / "TinyStoriesV2-GPT4-train_vocab_10000.json"
)
DEFAULT_MERGES = (
    REPO_ROOT
    / "outputs"
    / "tinystories"
    / "TinyStoriesV2-GPT4-train_merges_10000.txt"
)


def load_model(
    checkpoint_path: Path,
    config_path: Path,
    device: torch.device,
) -> TransformerLM:
    config = json.loads(config_path.read_text())
    model_keys = (
        "vocab_size",
        "context_length",
        "d_model",
        "num_layers",
        "num_heads",
        "d_ff",
        "rope_theta",
    )
    model_kwargs = {key: config["model"][key] for key in model_keys}
    model = TransformerLM(**model_kwargs, device=device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="从 TinyStories Transformer LM 生成文本")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--merges", type=Path, default=DEFAULT_MERGES)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = BPETokenizer.from_files(
        str(args.vocab),
        str(args.merges),
        special_tokens=["<|endoftext|>"],
    )
    model = load_model(args.checkpoint, args.config, device)

    completion = generate(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token="<|endoftext|>",
    )
    text = args.prompt + completion

    print(f"prompt: {args.prompt!r}")
    print(
        f"temperature={args.temperature}, top_p={args.top_p}, "
        f"max_new_tokens={args.max_new_tokens}, seed={args.seed}"
    )
    print("=" * 80)
    print(text)
    print("=" * 80)
    print(f"generated characters: {len(completion)}")
    print(f"generated tokens (re-encoded): {len(tokenizer.encode(completion))}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            f"# Generated text\n\n"
            f"- checkpoint: `{args.checkpoint}`\n"
            f"- temperature: {args.temperature}\n"
            f"- top_p: {args.top_p}\n"
            f"- max_new_tokens: {args.max_new_tokens}\n"
            f"- seed: {args.seed}\n\n"
            f"## Prompt\n\n{args.prompt}\n\n"
            f"## Output\n\n{text}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
