import multiprocessing
import os
from collections import Counter, defaultdict

import regex as re

from .pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = re.compile(PAT)

# 小语料用串行更快，避免进程池启动开销。
PARALLEL_FILE_SIZE_THRESHOLD = 16 * 1024 * 1024
MAX_PROCESSES = 16


def _count_pretokens_text(
    text: str,
    special_tokens: list[str],
) -> Counter[str]:
    """统计一段文本中的 pre-token 频次，返回以字符串为 key 的 Counter。"""
    if special_tokens:
        # 长的 token 优先，避免一个 special token 是另一个的前缀。
        special_tokens = sorted(special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in special_tokens)
        chunks = re.split(pattern, text)
    else:
        chunks = [text]

    counts: Counter[str] = Counter()
    for chunk in chunks:
        counts.update(match.group() for match in PAT_RE.finditer(chunk))
    return counts


def _count_pretokens_chunk(
    args: tuple[str, int, int, list[str]],
) -> Counter[str]:
    """multiprocessing worker：统计一个字节区间内的 pre-token。"""
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    # 分块边界落在 special token 的起始位置，不会切断 UTF-8 字符。
    text = data.decode("utf-8", errors="ignore")
    # 与 open(..., "r", encoding="utf-8") 的 universal newline 行为保持一致。
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _count_pretokens_text(text, special_tokens)


def _convert_pretoken_keys(
    str_counts: Counter[str],
) -> Counter[tuple[bytes, ...]]:
    """只对 unique pre-token 做一次 bytes tuple 转换。"""
    counts: Counter[tuple[bytes, ...]] = Counter()
    for token, freq in str_counts.items():
        token_bytes = token.encode("utf-8")
        key = tuple(bytes([b]) for b in token_bytes)
        counts[key] += freq
    return counts


class BPETrainer:
    def __init__(self,
                 input_path: str,
                 vocab_size: int,
                 special_tokens: list[str]):
        self.input_path = input_path
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens
        self.vocab: dict[int, bytes] | None = None
        self.merges: list[tuple[bytes, bytes]] | None = None


    def train(self, num_processes: int | None = None) -> None:
        """训练一个 BPETrainer"""
        # 初始化词表
        self._init_vocab()

        # 需要合并的次数
        num_merges = self.vocab_size - len(self.vocab)
        if num_merges < 0:
            raise ValueError("Too small vocab size")

        # pretokenize
        pre_token_counts: dict[tuple[bytes, ...], int] = self._pre_tokenization(
            num_processes
        )

        # 合并
        self.merges = self._bpe_merge(pre_token_counts, num_merges)

        # 根据合并的结果计算最终词表
        self._extend_vocab_with_merges()


    def get_vocab_and_merges(self) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        if self.vocab is None or self.merges is None:
            raise Exception("BPETrainer not trained yet, run BPETrainer.train() first")
        return self.vocab, self.merges

    def _init_vocab(self):
        """初始化词表：0-255+特殊token"""
        # 0-255
        self.vocab = {i: bytes([i]) for i in range(0, 256)}

        # 特殊token
        next_id = len(self.vocab)
        for special_token in self.special_tokens:
            self.vocab[next_id] = special_token.encode("utf-8")
            next_id += 1

    def _extend_vocab_with_merges(self) -> None:
        """按 merges 顺序把合并出的 token 追加到 vocab。"""
        assert self.vocab is not None
        assert self.merges is not None

        next_id = len(self.vocab)
        for token1, token2 in self.merges:
            self.vocab[next_id] = token1 + token2
            next_id += 1

    def _pre_tokenization(
        self,
        num_processes: int | None = None,
    ) -> dict[tuple[bytes, ...], int]:
        """预分词；大文件自动使用多进程并行统计。"""
        if num_processes is None:
            num_processes = self._default_num_processes()
        num_processes = max(1, int(num_processes))

        if num_processes > 1 and self.special_tokens:
            tasks = self._build_chunk_tasks(num_processes)
            if len(tasks) > 1:
                str_counts = self._parallel_pretokenize(tasks, num_processes)
                return _convert_pretoken_keys(str_counts)

        # 小文件、没有 special token 或无法分块时走串行。
        with open(self.input_path, "r", encoding="utf-8") as f:
            text = f.read()
        str_counts = _count_pretokens_text(text, self.special_tokens)
        return _convert_pretoken_keys(str_counts)

    def _default_num_processes(self) -> int:
        """小文件或没有 special token 时返回 1。"""
        file_size = os.path.getsize(self.input_path)
        if file_size < PARALLEL_FILE_SIZE_THRESHOLD or not self.special_tokens:
            return 1

        # 优先使用进程可用的 CPU 亲和性；没有该接口时退回 cpu_count。
        affinity = getattr(os, "sched_getaffinity", None)
        available = len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
        return max(1, min(available, MAX_PROCESSES))

    def _build_chunk_tasks(
        self,
        num_processes: int,
    ) -> list[tuple[str, int, int, list[str]]]:
        """用第一个 special token 作为分块锚点，生成 worker 任务。"""
        # 用最长的 special token 作为分块锚点，避免边界落在另一个 special token 内部。
        split_token = max(self.special_tokens, key=len).encode("utf-8")
        with open(self.input_path, "rb") as f:
            boundaries = find_chunk_boundaries(
                f,
                desired_num_chunks=num_processes * 2,
                split_special_token=split_token,
            )

        path = os.fspath(self.input_path)
        return [
            (path, start, end, self.special_tokens)
            for start, end in zip(boundaries[:-1], boundaries[1:])
            if end > start
        ]

    @staticmethod
    def _parallel_pretokenize(
        tasks: list[tuple[str, int, int, list[str]]],
        num_processes: int,
    ) -> Counter[str]:
        """多进程统计各块，并在主进程合并 Counter。"""
        total: Counter[str] = Counter()
        processes = min(num_processes, len(tasks))

        with multiprocessing.Pool(processes=processes) as pool:
            for partial in pool.imap_unordered(
                _count_pretokens_chunk,
                tasks,
                chunksize=1,
            ):
                total.update(partial)

        return total

    @staticmethod
    def _merge_pair_in_word(
        word: tuple[bytes, ...],
        pair: tuple[bytes, bytes],
    ) -> tuple[bytes, ...]:
        """在一个 word 内从左到右合并所有不重叠的 pair。"""
        first, second = pair
        merged: list[bytes] = []
        i = 0
        while i < len(word):
            if (
                i + 1 < len(word)
                and word[i] == first
                and word[i + 1] == second
            ):
                merged.append(first + second)
                i += 2
            else:
                merged.append(word[i])
                i += 1
        return tuple(merged)

    @staticmethod
    def _add_word_pairs(
        word: tuple[bytes, ...],
        freq: int,
        pair_counts: Counter[tuple[bytes, bytes]],
        pair_to_words: defaultdict[
            tuple[bytes, bytes], set[tuple[bytes, ...]]
        ],
    ) -> None:
        """把一个 word 的所有相邻 pair 贡献加入统计。"""
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(word)

    @staticmethod
    def _remove_word_pairs(
        word: tuple[bytes, ...],
        freq: int,
        pair_counts: Counter[tuple[bytes, bytes]],
        pair_to_words: defaultdict[
            tuple[bytes, bytes], set[tuple[bytes, ...]]
        ],
    ) -> None:
        """把一个 word 的所有相邻 pair 贡献从统计中移除。"""
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            # 如果这个pair在其它word中也出现了，剩余的次数
            remaining = pair_counts.get(pair, 0) - freq     
            if remaining > 0:
                pair_counts[pair] = remaining
                pair_to_words[pair].discard(word)
            else:
                pair_counts.pop(pair, None)
                pair_to_words.pop(pair, None)

    @classmethod
    def _build_pair_stats(
        cls,
        word_freqs: dict[tuple[bytes, ...], int],
    ) -> tuple[
        Counter[tuple[bytes, bytes]],
        defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    ]:
        """根据 word 频次表构建 pair 频次和 pair → words 索引。"""
        pair_counts: Counter[tuple[bytes, bytes]] = Counter()
        pair_to_words: defaultdict[
            tuple[bytes, bytes], set[tuple[bytes, ...]]
        ] = defaultdict(set)

        for word, freq in word_freqs.items():
            cls._add_word_pairs(word, freq, pair_counts, pair_to_words)

        return pair_counts, pair_to_words

    @staticmethod
    def _select_best_pair(
        pair_counts: Counter[tuple[bytes, bytes]],
    ) -> tuple[bytes, bytes]:
        """返回频次最高、平局时字典序更大的 pair。"""
        return max(pair_counts, key=lambda p: (pair_counts[p], p))

    @classmethod
    def _apply_merge(
        cls,
        word_freqs: dict[tuple[bytes, ...], int],
        pair_counts: Counter[tuple[bytes, bytes]],
        pair_to_words: defaultdict[
            tuple[bytes, bytes], set[tuple[bytes, ...]]
        ],
        best_pair: tuple[bytes, bytes],
    ) -> None:
        """在 word_freqs 中合并 best_pair，并增量更新 pair 统计。"""
        affected_words = list(pair_to_words.get(best_pair, ()))

        for word in affected_words:
            freq = word_freqs.pop(word, 0)
            if freq == 0:
                continue

            cls._remove_word_pairs(word, freq, pair_counts, pair_to_words)
            new_word = cls._merge_pair_in_word(word, best_pair)
            word_freqs[new_word] = word_freqs.get(new_word, 0) + freq
            cls._add_word_pairs(new_word, freq, pair_counts, pair_to_words)

        # 合并完成后 best_pair 不应再出现；清掉可能的残留。
        pair_counts.pop(best_pair, None)
        pair_to_words.pop(best_pair, None)

    def _bpe_merge(
        self,
        pre_token_counts: dict[tuple[bytes, ...], int],
        num_merges: int,
    ) -> list[tuple[bytes, bytes]]:
        """反复合并最高频的相邻 pair，返回按创建顺序排列的 merges。"""
        word_freqs: dict[tuple[bytes, ...], int] = dict(pre_token_counts)
        pair_counts, pair_to_words = self._build_pair_stats(word_freqs)

        merges: list[tuple[bytes, bytes]] = []

        while len(merges) < num_merges and pair_counts:
            best_pair = self._select_best_pair(pair_counts)
            merges.append(best_pair)
            self._apply_merge(word_freqs, pair_counts, pair_to_words, best_pair)

        return merges