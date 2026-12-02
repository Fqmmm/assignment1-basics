"""语言模型解码：temperature scaling、top-p sampling 和 EOS 停止。"""

from __future__ import annotations

import torch

from cs336_basics.bpe_tokenizer import BPETokenizer


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """保留累计概率达到 top_p 的最小 token 集合，并重新归一化。"""
    if top_p >= 1.0:
        return probs
    if top_p <= 0.0:
        result = torch.zeros_like(probs)
        result.scatter_(
            -1,
            probs.argmax(dim=-1, keepdim=True),
            1.0,
        )
        return result

    sorted_probs, sorted_indices = torch.sort(
        probs,
        dim=-1,
        descending=True,
    )
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    # 保留“跨过阈值”的那个 token，因此用 cumulative - prob。
    remove = cumulative - sorted_probs >= top_p
    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    filtered = torch.zeros_like(probs)
    filtered.scatter_(-1, sorted_indices, sorted_probs)
    return filtered


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    """从最后一维 logits 中采样一个 token。"""
    if temperature < 0:
        raise ValueError("temperature 不能为负数")

    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    probs = torch.softmax(logits / temperature, dim=-1)
    probs = _top_p_filter(probs, top_p)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token: str = "<|endoftext|>",
    context_length: int | None = None,
) -> str:
    """给定 prompt 生成一段 completion。

    Args:
        model: TransformerLM。
        tokenizer: 与模型匹配的 BPETokenizer。
        prompt: 输入文本。
        max_new_tokens: 最多生成多少个 token。
        temperature: 0 表示贪心，越大越随机。
        top_p: nucleus sampling 阈值；1.0 表示不截断。
        eos_token: 遇到这个 special token 时停止。
        context_length: 模型最大上下文长度；默认读取 model.context_length。

    Returns:
        新生成的文本，不包含 prompt 本身。
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能为负数")
    if max_new_tokens == 0:
        return ""

    if context_length is None:
        context_length = getattr(model, "context_length", None)
    if context_length is None:
        raise ValueError("无法确定 context_length")

    prompt_ids = tokenizer.encode(prompt)
    eos_id = tokenizer.special_token_to_id.get(eos_token)

    # 空 prompt 时用 EOS 作为起始 token，保证模型至少有一个输入。
    if not prompt_ids:
        if eos_id is None:
            raise ValueError("空 prompt 需要 tokenizer 中存在 eos_token")
        prompt_ids = [eos_id]

    device = next(model.parameters()).device
    ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    was_training = model.training
    model.eval()
    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        # 只截取最近的 context_length 个 token。
        input_ids = ids[:, -context_length:]
        logits = model(input_ids)[:, -1, :]
        next_id = _sample_next_token(logits, temperature, top_p)

        token_id = int(next_id.item())

        # EOS 只用于停止生成，不作为输出文本的一部分。
        if eos_id is not None and token_id == eos_id:
            break

        generated_ids.append(token_id)
        ids = torch.cat([ids, next_id], dim=1)

    if was_training:
        model.train()

    return tokenizer.decode(generated_ids)
