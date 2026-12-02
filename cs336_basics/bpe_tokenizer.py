"""字节级 BPE tokenizer：把文本编码成 token ID，并把 token ID 解码回文本。"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = re.compile(PAT)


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


def _decode_gpt2_token(token: str, byte_decoder: dict[str, int]) -> bytes:
    """把 GPT-2 的 byte-unicode 字符串还原成原始 bytes。"""
    return bytes(byte_decoder[ch] for ch in token)


class BPETokenizer:
    """由 :class:`BPETrainer` 训练得到的字节级 BPE tokenizer。

    vocab 和 merges 与训练时保持一致：
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens or [])

        self.token_to_id: dict[bytes, int] = {
            token: token_id for token_id, token in self.vocab.items()
        }
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._bpe_cache: dict[bytes, tuple[bytes, ...]] = {}

        # special token 分成两步处理：补全词表、构建匹配正则。
        self._add_special_tokens()
        self._build_special_regex()

    def _add_special_tokens(self) -> None:
        """把 vocab 中缺失的 special token 追加进去，并建立 ID 映射。"""
        next_id = max(self.vocab, default=-1) + 1
        self.special_token_to_id: dict[str, int] = {}

        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            token_id = self.token_to_id.get(token_bytes)
            if token_id is None:
                token_id = next_id
                next_id += 1
                self.vocab[token_id] = token_bytes
                self.token_to_id[token_bytes] = token_id
            self.special_token_to_id[token] = token_id

    def _build_special_regex(self) -> None:
        """编译 special token 的匹配正则；按长度降序处理重叠。"""
        if not self.special_tokens:
            self._special_re = None
            return

        ordered = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in ordered)
        self._special_re = re.compile(pattern)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> BPETokenizer:
        """加载 train_bpe.py 写出的 GPT-2 格式 vocab/merges 文件。"""
        byte_decoder = {v: k for k, v in _bytes_to_unicode().items()}

        with open(vocab_filepath, encoding="utf-8") as f:
            vocab_json = json.load(f)
        vocab = {
            int(token_id): _decode_gpt2_token(token, byte_decoder)
            for token, token_id in vocab_json.items()
        }

        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                if len(parts) != 2:
                    continue
                token1, token2 = parts
                merges.append(
                    (
                        _decode_gpt2_token(token1, byte_decoder),
                        _decode_gpt2_token(token2, byte_decoder),
                    )
                )

        return cls(vocab, merges, special_tokens)
    
    def _bpe(self, pretoken: bytes) -> tuple[bytes, ...]:
        """对单个 pre-token 应用已学到的 merge，返回合并后的 token。"""
        cached = self._bpe_cache.get(pretoken)
        if cached is not None:
            return cached

        symbols = [bytes([b]) for b in pretoken]

        while len(symbols) > 1:
            best_pair: tuple[bytes, bytes] | None = None
            best_rank: int | None = None

            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break

            merged: list[bytes] = []
            i = 0
            while i < len(symbols):
                if (
                    i + 1 < len(symbols)
                    and symbols[i] == best_pair[0]
                    and symbols[i + 1] == best_pair[1]
                ):
                    merged.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        result = tuple(symbols)
        self._bpe_cache[pretoken] = result
        return result

    def _encode_ordinary(self, text: str) -> list[int]:
        """不处理 special token，直接对普通文本做预分词和 BPE。"""
        ids: list[int] = []
        for match in PAT_RE.finditer(text):
            pretoken = match.group().encode("utf-8")
            for token in self._bpe(pretoken):
                ids.append(self.token_to_id[token])
        return ids

    def encode(self, text: str) -> list[int]:
        """把文本编码成整数 token ID 列表。"""
        if not text:
            return []

        ids: list[int] = []
        pos = 0

        if self._special_re is not None:
            for match in self._special_re.finditer(text):
                if match.start() > pos:
                    ids.extend(self._encode_ordinary(text[pos:match.start()]))
                ids.append(self.special_token_to_id[match.group()])
                pos = match.end()

        if pos < len(text):
            ids.extend(self._encode_ordinary(text[pos:]))

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """惰性编码字符串可迭代对象，例如文件句柄。"""
        # 保留尾部空白，确保跨 chunk 的连续换行与拼接后整体编码一致。
        pending = ""
        self._bpe_cache.clear()

        for chunk in iterable:
            if not chunk:
                continue

            text = pending + chunk
            split = len(text.rstrip())
            pending = text[split:]

            if split:
                yield from self.encode(text[:split])

            # 流式编码时限制缓存占用的内存。
            self._bpe_cache.clear()

        if pending:
            yield from self.encode(pending)
        self._bpe_cache.clear()

    def decode(self, ids: list[int]) -> str:
        """把 token ID 解码回文本。"""
        data = b"".join(self.vocab[token_id] for token_id in ids)
        return data.decode("utf-8", errors="replace")

