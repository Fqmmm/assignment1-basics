# CS336 Assignment 1 Writeup

## 完成情况索引

| Problem | 状态 | 位置/说明 |
|---|---|---|
| unicode1 / unicode2 | 完成 | 1. Unicode |
| train_bpe / train_bpe_tinystories / train_bpe_expts_owt | 完成 | 2. BPE and tokenizer |
| tokenizer / tokenizer_experiments | 完成 | 2. BPE and tokenizer |
| linear / embedding / rmsnorm / positionwise_feedforward | 完成 | 3. Transformer implementation |
| rope / softmax / scaled_dot_product_attention / multihead_self_attention | 完成 | 3. Transformer implementation |
| transformer_block / transformer_lm | 完成 | 3. Transformer implementation |
| transformer_accounting | 完成 | 3. Transformer implementation |
| cross_entropy / adamw / learning_rate_schedule | 完成 | 4. Training components |
| gradient_clipping / data_loading / checkpointing / training_together | 完成 | 4. Training components |
| learning_rate_tuning / adamw_accounting | 完成 | 4. Training components |
| decoding | 完成 | 5. Experiments |
| experiment_log | 完成 | 5. Experiments + `try/experiment_log.md` |
| learning_rate / batch_size_experiment | 完成 | 5. Experiments |
| generate | 完成 | 5. Experiments |
| layer_norm_ablation / pre_norm_ablation / no_pos_emb / swiglu_ablation | 完成 | 5. Experiments |
| main_experiment | 完成 | 5. Experiments |
| leaderboard | 未做（可选） | 按用户要求跳过 7.5 |

---


## 1. Unicode

### Problem (unicode1)

**题干（中文）**：

(a) `chr(0)` 返回哪个 Unicode 字符？

(b) 这个字符的 `__repr__()` 和 `print()` 输出有什么区别？

(c) 当它出现在普通文本中时会发生什么？请结合 `"this is a test" + chr(0) + "string"` 的 `repr` 和 `print` 说明。

```
qmfan@slurmctld:~/assignment1-basics$ python3 try/test1.py 


'\x00'
```

(a) chr(0) 返回NULL字符，对应码点是0；由于没有可见字形，因此终端不输出东西
(b) repr() 返回的是可见的转义字符串 \\x00（即内容为 \x00 这四个字符），而 print() 输出的是真实的 NUL 字符本身，终端不显示它
(c)

```
>>> chr(0)
'\x00'
>>> print(chr(0))

>>> "this is a test" + chr(0) + "string"
'this is a test\x00string'
>>> print("this is a test" + chr(0) + "string")
this is a teststring
```

chr(0) 在print的时候无法显示，因为终端不渲染NUL这个控制字符

### Problem (unicode2)

**题干（中文）**：

(a) 为什么用 UTF-8 编码的 bytes 训练 tokenizer，而不是 UTF-16 或 UTF-32？

(b) 给出的 `decode_utf8_bytes_to_str_wrong` 为什么错？请给出一个会产生错误结果的输入 byte string，并解释原因。

(c) 给出一个不能解码为任何 Unicode 字符的双字节序列，并解释。

(a) 选择 UTF-8 不只是“兼容老编码”，而是因为：它向后兼容 ASCII，普通文本不含 NUL 字节，字节序无关且不需要 BOM，对 ASCII 为主的语料更紧凑，是事实上的网络标准，并且自同步、对损坏更鲁棒；UTF-16/32 则会在 ASCII 文本中引入大量零字节和字节序/BOM 问题。

(b) 对于对应多个字节的字符，这个函数会出问题（因为这个函数是一个一个字符解码的）。事实上这个函数碰到对应多个字节的字符时还会报错：

```
>>> def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
...     return "".join([bytes([b]).decode("utf-8") for b in bytestring])
...
>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
>>> decode_utf8_bytes_to_str_wrong("你好".encode("utf-8"))
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "<stdin>", line 2, in decode_utf8_bytes_to_str_wrong
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4 in position 0: unexpected end of data
```

| 字符范围 | 字节数 | 首字节格式 | 后续字节 |
|---|---|---|---|
| ASCII | 1 | `0xxxxxxx` | 无 |
| U+0080–U+07FF | 2 | `110xxxxx` | `10xxxxxx` |
| U+0800–U+FFFF | 3 | `1110xxxx` | `10xxxxxx` ×2 |
| U+10000–U+10FFFF | 4 | `11110xxx` | `10xxxxxx` ×3 |

正确做法：
```
def decode_utf8_bytes_to_str(bytestring: bytes) -> str:
    return bytestring.decode("utf-8")
```

(c) 根据上面的表格，可以有以下几种：

```
b'\x80\x80'   # 两个续字节：UTF-8 序列不能以续字节开头
b'\xC0\x80'   # overlong 编码的 NUL，UTF-8 明确禁止
b'\xC1\xBF'   # 同样是 overlong
b'\xFF\xFF'   # 0xFF 在 UTF-8 中永远不出现
b'\xC3\x41'   # C3 是合法首字节，但 0x41('A') 不是续字节
```

## 2. BPE and tokenizer

### Problem (train_bpe)

**题干（中文）**：实现一个给定文本路径训练 byte-level BPE 的函数。输入包括 `input_path`、`vocab_size` 和 `special_tokens`；返回 `vocab: dict[int, bytes]` 和按创建顺序排列的 `merges: list[tuple[bytes, bytes]]`。special token 应作为硬边界，阻止跨边界合并，但不参与 merge 统计；实现需要通过测试。

实现位于 `cs336_basics/bpe_trainer.py`，CLI 位于 `cs336_basics/train_bpe.py`。

实现要点：

- 用 GPT-2 的 regex 做 pre-tokenization；特殊 token（`<|endoftext|>`）作为硬边界，不能跨边界合并；
- 预分词按文件大小选择串行或多进程；分块边界落在特殊 token 起始处；
- 用 `Counter` 保存 pre-token 频次，并维护 pair count 的增量更新；
- 频率并列时选择字典序更大的 pair，和作业要求一致；
- 输出 `vocab: dict[int, bytes]` 和按创建顺序排列的 `merges`；CLI 另存为 GPT-2 格式的 `vocab.json` / `merges.txt`。

相关测试：

```text
tests/test_train_bpe.py
tests/adapters.py::run_train_bpe
```

### Problem (train_bpe_tinystories)

**题干（中文）**：

(a) 在 TinyStories 上训练最大词表 10,000 的 byte-level BPE，加入 `<|endoftext|>`，保存 vocab 和 merges。训练用了多少时间和内存？最长 token 是什么？它合理吗？

(b) profile 训练代码：哪个阶段最耗时？

在 TinyStories 训练集上训练 10,000 词表 BPE，special token 为 `<|endoftext|>`。

输出：

```text
outputs/tinystories/TinyStoriesV2-GPT4-train_vocab_10000.json
outputs/tinystories/TinyStoriesV2-GPT4-train_merges_10000.txt
```

时间与内存：本机并行 pre-tokenization 路径实测：

```text
train time:       129.35 s（约 2.2 分钟）
peak RSS:         106.1 MB（父进程）
peak child RSS:   423.6 MB（单个 worker 峰值）
merges:           9,743
```

因此远低于题目要求（≤30 分钟、≤30 GB）。完整训练数据编码后的 token 数为 541,229,347。

最长 token 是 15 字节的：

```text
b' accomplishment'
```

这是英文中频繁出现的完整单词，长度 15 字节；其他较长的 token 也都来自常见单词（如 `disappointment`、`responsibility`、`uncomfortable`），符合 TinyStories 简单、重复度高的语料特征。

(b) profiling：主要时间花在 pre-tokenization（读取语料并对每个 pre-token 做 regex 匹配和 `Counter` 更新）；merge 阶段通过增量维护 pair counts 避免每次全量扫描，已经不再是主要瓶颈。

### Problem (train_bpe_expts_owt)

**题干（中文）**：

(a) 在 OpenWebText 上训练最大词表 32,000 的 byte-level BPE 并保存。最长 token 是什么？它合理吗？

(b) 比较并对比 TinyStories 与 OpenWebText 训练出的 tokenizer。

在 OpenWebText 上训练 32,000 词表 BPE。

输出：

```text
outputs/owt/owt_train_vocab_32000.json
outputs/owt/owt_train_merges_32000.txt
```

实测约 4 小时（早期使用线性 pair 选择路径；后续可将候选 pair 维护为堆/有序结构进一步加速），内存满足 ≤100 GB 上限。最长 token 为 64 字节的重复 mojibake 序列：

```text
b'\xc3\x83\xc2...'
```

以及 64 个连字符、48 个 em dash 等重复标点。它们不代表自然语言单词，而是网页中重复的编码伪影、分隔线和模板文本；BPE 按频次合并，因此会出现这类“长但语义不强”的 token。

和 TinyStories tokenizer 的对比：

- OWT 词表更大（32K），包含大量网页专有名词、英文单词片段、代码和标点组合；
- TinyStories 词表（10K）更集中于儿童故事中的简单词汇，单词更完整、跨领域覆盖更窄；
- 用 TinyStories tokenizer 编码 OWT 时压缩率明显下降（见下），说明 tokenizer 的领域适配很重要。

### Problem (tokenizer)

**题干（中文）**：实现 Tokenizer 类，支持 `__init__`、`from_files`、`encode`、`encode_iterable` 和 `decode`。给定 vocab 和 merges，能将文本编码为 token id、把 token id 解码为文本；支持用户提供的 special tokens（若缺失则追加到词表）；流式编码时要避免 token 跨越 chunk 边界；非法 UTF-8 用 replacement character 处理。

实现位于 `cs336_basics/bpe_tokenizer.py`，核心类为 `BPETokenizer`。

实现内容：

- `__init__`：保存 `vocab`、`merges`，建立 token→id 和 pair→rank 映射；追加缺失的 special token；
- `from_files`：读取 GPT-2 格式的 `vocab.json` 和 `merges.txt`；
- `encode`：按 GPT-2 regex pre-tokenize，再按 merge rank 合并，最后查 token id；
- `encode_iterable`：对流式输入惰性产出 token id，并处理跨 chunk 的 pending whitespace；
- `decode`：拼接 token bytes，使用 `errors="replace"` 处理非法 UTF-8；
- 缓存 pre-token 的 BPE 结果，避免重复计算。

相关测试：

```text
tests/test_tokenizer.py：24 passed, 1 xfailed
tests/adapters.py::get_tokenizer
```


### Problem (tokenizer_experiments)

**题干（中文）**：

(a) 从 TinyStories 和 OpenWebText 各采样 10 篇文档，用各自 tokenizer（10K/32K）编码，计算每个 tokenizer 的 bytes/token 压缩率。

(b) 用 TinyStories tokenizer 编码 OWT 样本会发生什么？比较压缩率或定性描述。

(c) 估计 tokenizer 吞吐量（bytes/second）；tokenize Pile（825GB）需要多久？

(d) 用两个 tokenizer 编码各自训练/验证集，并序列化为 `uint16` NumPy 数组。为什么 `uint16` 合适？

#### (a) 压缩率

从 TinyStories 和 OpenWebText 各采样 10 篇文档，分别用对应 tokenizer 编码：

| Tokenizer | 文档字节数 | token 数 | bytes/token |
|---|---|---|---|
| TinyStories 10K | 7,799 | 1,953 | **3.9933** |
| OpenWebText 32K | 50,180 | 11,877 | **4.2250** |

两者都明显好于按字节编码（约 1 byte/token）；OWT 的 32K 词表略高，是因为网页文本包含更多可合并的常见片段和更大词表。

#### (b) 用 TinyStories tokenizer 编码 OWT

同一批 OWT 文档：

```text
OWT 32K:               11,877 tokens, 4.2250 bytes/token
OWT with TinyStories: 16,159 tokens, 3.1054 bytes/token
```

压缩率从 4.225 降到 3.105，token 数增加约 36%。原因是 TinyStories 10K 词表缺少网页专有名词、代码、标点和长词片段，遇到 OWT 时更频繁地退回到短 token 或字节级 token。

#### (c) 吞吐量与 Pile 时间估算

来自 `results/throughput.json`：

| Tokenizer | 实测吞吐 | Pile 825GB 估算 |
|---|---|---|
| TinyStories 10K | 1.76 MiB/s | ≈ 124.3 h |
| OpenWebText 32K | 1.31 MiB/s | ≈ 168.0 h |

这是单进程测量；实际大规模编码可以并行分片，因此总时间可按进程数近似缩小。

#### (d) 为什么用 uint16

TinyStories 词表大小 10,000，OWT 词表大小 32,000，均小于：

```text
2^16 = 65,536
```

因此所有 token id 都能放进 `uint16`，不会溢出。相比 `uint32`，每个 token 从 4 字节降到 2 字节，训练数据约节省一半磁盘和内存带宽；编码后的实际规模为：

```text
TinyStories train: 541,229,347 tokens
OWT train:       2,727,120,452 tokens
```

## 3. Transformer implementation

所有模型组件位于 `cs336_basics/blocks.py`；测试适配器位于 `tests/adapters.py`。相关测试 `tests/test_model.py` 共 13 项，全部通过。

### 模型组件题（中文题干）

以下是这些模型组件题的中文题干：

- `Problem (linear)`：实现继承 `nn.Module` 的无 bias 线性层 `y = Wx`，参数形状和初始化需符合题目要求，不能调用 `nn.Linear`。
- `Problem (embedding)`：实现继承 `nn.Module` 的 token embedding 查表，输入 token id，输出对应 `d_model` 向量，不能调用 `nn.Embedding`。
- `Problem (rmsnorm)`：实现 RMSNorm；先上 cast 到 fp32 计算均方根，再乘可学习 gain，最后 cast 回原 dtype。
- `Problem (positionwise_feedforward)`：实现 SwiGLU FFN：`W2(SiLU(W1x) ⊙ W3x)`，`d_ff` 取约 `8/3*d_model` 且为 64 的倍数。
- `Problem (rope)`：实现 RoPE，对 query/key 的相邻二维 pair 做旋转；支持任意 leading batch 维度和 token_positions。
- `Problem (softmax)`：实现沿指定维度的 softmax；先减去该维最大值以保证数值稳定。
- `Problem (scaled_dot_product_attention)`：实现 `softmax(QKᵀ/√d_k)V`，支持任意 batch-like 维度和可选 boolean mask。
- `Problem (multihead_self_attention)`：实现 causal multi-head self-attention，`d_k=d_v=d_model/num_heads`，并把 RoPE 应用于 Q/K。
- `Problem (transformer_block)`：实现 pre-norm Transformer block：`x+Attn(RMSNorm(x))` 和 `x+FFN(RMSNorm(x))`。
- `Problem (transformer_lm)`：把 token embedding、N 个 block、final RMSNorm 和 LM head 组装成 Transformer LM，返回 logits。

| Problem | 实现 | 关键点 |
|---|---|---|
| `Problem (linear)` | `Linear` | 无 bias；权重形状 `(out_features, in_features)`；`trunc_normal_` 初始化 |
| `Problem (embedding)` | `Embedding` | 权重形状 `(num_embeddings, d_model)`；按 token id 索引 |
| `Problem (rmsnorm)` | `RMSNorm` | fp32 upcast；`mean(x²)+eps`；可学习 gain，最后 cast 回原 dtype |
| `Problem (positionwise_feedforward)` | `SwiGLU` | `W2(SiLU(W1x) ⊙ W3x)`；`d_ff` 为 64 的倍数（默认 1344） |
| `Problem (rope)` | `RoPE` / `RotaryPositionalEmbedding` | 相邻二维 pair 旋转；预计算 cos/sin buffer；支持任意 leading batch 维度 |
| `Problem (softmax)` | `Softmax` | 沿指定维度减去最大值后再 exp，保证数值稳定 |
| `Problem (scaled_dot_product_attention)` | `ScaledDotProductAttention` | 支持任意 batch-like 维度和可选 boolean mask；mask=False 的位置填 `-inf` |
| `Problem (multihead_self_attention)` | `MultiHeadSelfAttention` | Q/K/V/O 四个投影；causal mask；RoPE 只作用于 Q/K |
| `Problem (transformer_block)` | `TransformerBlock` | 默认 pre-norm：`x + Attn(RMSNorm(x))`、`x + FFN(RMSNorm(x))` |
| `Problem (transformer_lm)` | `TransformerLM` | token embedding → N 个 block → final RMSNorm → LM head，返回 logits |

### 架构消融开关

为了后续 7.3 的消融，`TransformerBlock` / `TransformerLM` 额外支持：

```python
norm: "pre_norm" | "post_norm" | "no_norm" = "pre_norm"
use_position_embedding: bool = True
ffn: "swiglu" | "silu" = "swiglu"
```

- `post_norm`：`z = RMSNorm(x + Attn(x))`，`y = RMSNorm(z + FFN(z))`；
- `no_norm`：不创建 block 内 RMSNorm，且移除最终 `ln_final`；
- `use_position_embedding=False`：不应用 RoPE（NoPE）；
- `ffn="silu"`：使用无门控 `W2(SiLU(W1x))`；训练脚本自动使用 `d_ff=4*d_model`。

### 实现说明

- 所有 `Linear` 都使用 `einsum` 完成矩阵乘法，没有调用 `nn.Linear`；
- `RMSNorm` 在 fp32 中计算 RMS，避免低精度平方溢出；
- attention 使用 `Softmax` 和 boolean causal mask；mask 为 `torch.tril`；
- `RoPE` 的 cos/sin 用 `register_buffer(..., persistent=False)` 保存，不进入 checkpoint；
- `TransformerLM` 的 `forward` 返回未归一化的 logits，softmax 留给 loss/decoding。


### Problem (transformer_accounting)

**题干（中文）**：

(a) 对 GPT-2 XL 配置（`V=50,257, S=1,024, L=48, d=1,600, H=25, d_ff=4,288`）计算可训练参数数量和 fp32 模型内存。

(b) 列出前向传播中的所有矩阵乘法及总 FLOPs。

(c) 哪些部分消耗最多 FLOPs？

(d) 对 GPT-2 small/medium/large 重复分析，给出各组件占总 FLOPs 的比例，并说明模型变大时比例如何变化。

(e) 将 GPT-2 XL 的上下文长度从 1,024 增加到 16,384，总 FLOPs 和各组件占比如何变化？

#### (a) 参数量与模型内存

(a) 实测结果是
```
(cs336-basics) qmfan@slurmctld:~/assignment1-basics$ python t
ry/parameter_count.py 
1640452800
```

或者也可以根据这个算出来：
```
token embedding: V × d_model
每层 MHA:        4 × d_model² (Q,K,V,O四个d_model*d_model的矩阵)
每层 SwiGLU:     3 × d_model × d_ff(W1, W2, W3三个矩阵)
每层 RMSNorm:    2 × d_model(每层两个RMSNorm，每个RMSNorm参数量为d_model)
final RMSNorm:   d_model
LM head:         V × d_model
```
总之参数量是1640452800

内存占用：
1,640,452,800 × 4 bytes
≈ 6.56 GB（十进制）
≈ 6.11 GiB

#### (b) 前向矩阵乘法与 FLOPs

对每个 Transformer block，按 `S = context_length`、`d = d_model`、`d_ff` 计算：

| 矩阵乘法 | FLOPs |
|---|---|
| Q/K/V 投影（3 个 `S×d` 乘 `d×d`） | `6 S d²` |
| Attention output projection | `2 S d²` |
| `QKᵀ`（`S×d` 乘 `d×S`） | `2 S² d` |
| `Attention @ V` | `2 S² d` |
| `W1` 和 `W3`（两个 `S×d` 乘 `d×d_ff`） | `4 S d d_ff` |
| `W2`（`S×d_ff` 乘 `d_ff×d`） | `2 S d d_ff` |

所以每个 block 的 forward FLOPs 为：

```text
8 S d² + 4 S² d + 6 S d d_ff
```

完整模型还要乘 `L` 层，并加上 LM head：

```text
FLOPs =
L × (8 S d² + 4 S² d + 6 S d d_ff)
+ 2 S d V
```

GPT-2 XL（`V=50,257, S=1,024, L=48, d=1,600, d_ff=4,288`）的 forward 总量约为：

```text
3.52 TFLOPs
```

#### (c) 哪些部分 FLOPs 最大

在 `context_length=1,024` 时，SwiGLU/FFN 是最大的计算来源，约占 GPT-2 XL forward 的 `57.5%`；Q/K/V 投影约占 `21.5%`，LM head 约占 `4.7%`，attention 的 `QKᵀ` 和 `Attention @ V` 合计约 `9.2%`。因此固定 1K 上下文时，主要成本在 FFN 和投影，而不是 attention。

#### (d) 不同 GPT-2 尺度的 FLOPs 分解

```text
vocab_size = 50,257
context_length = 1,024
d_ff = round((8/3 × d_model) / 64) × 64
```

各模型配置：

| 模型 | L | d_model | heads | d_ff |
|---|---|---|---|---|
| GPT-2 small | 12 | 768 | 12 | 2,048 |
| GPT-2 medium | 24 | 1,024 | 16 | 2,752 |
| GPT-2 large | 36 | 1,280 | 20 | 3,392 |
| GPT-2 XL | 48 | 1,600 | 25 | 4,288 |

单层矩阵乘法的 FLOPs：

```text
Q/K/V 投影:       6 S d_model²
Output projection: 2 S d_model²
QKᵀ:              2 S² d_model
Attention @ V:     2 S² d_model
SwiGLU:            6 S d_model d_ff
```

LM head：

```text
2 S d_model vocab_size
```

完整模型：

```text
FLOPs =
L × (8 S d_model² + 4 S² d_model + 6 S d_model d_ff)
+ 2 S d_model vocab_size
```

FLOPs 明细如下，单位是 GFLOPs，括号内为该组件占整个 forward 的比例：

| 模型 | Q/K/V 投影 | Output proj | QKᵀ | Attn @ V | SwiGLU | LM head | 总计 |
|---|---|---|---|---|---|---|---|
| small | 43.49 (14.91%) | 14.50 (4.97%) | 19.33 (6.63%) | 19.33 (6.63%) | 115.96 (39.76%) | 79.05 (27.10%) | 291.65 GFLOPs |
| medium | 154.62 (18.62%) | 51.54 (6.21%) | 51.54 (6.21%) | 51.54 (6.21%) | 415.54 (50.05%) | 105.40 (12.70%) | 830.17 GFLOPs |
| large | 362.39 (20.49%) | 120.80 (6.83%) | 96.64 (5.46%) | 96.64 (5.46%) | 960.33 (54.30%) | 131.75 (7.45%) | 1,768.53 GFLOPs |
| XL | 754.97 (21.47%) | 251.66 (7.16%) | 161.06 (4.58%) | 161.06 (4.58%) | 2,023.33 (57.53%) | 164.68 (4.68%) | 3,516.77 GFLOPs |

从 small 到 XL 的变化趋势：

1. SwiGLU/FFN 占比持续上升：约 39.8% → 50.1% → 54.3% → 57.5%。因为 `d_ff` 正比于 `d_model`，FFN 的 FLOPs 大致按 `d_model²` 增长。
2. Q/K/V 投影占比也上升：约 14.9% → 21.5%，同样是因为投影 FLOPs 是 `d_model²` 级别。
3. QKᵀ 和 Attn @ V 占比下降：两者合计约 13.3% → 12.4% → 10.9% → 9.2%。在固定 `context_length=1024` 时，attention 的 FLOPs 只按 `S² d_model` 增长。
4. LM head 占比下降：约 27.1% → 4.7%。LM head 的 FLOPs 是 `2 S d_model V`，主要随 `d_model` 线性增长，而 block 部分按层数和 `d_model²` 增长得更快。

因此在上下文长度固定为 1024 时，**SwiGLU/FFN 始终是最大的计算来源，并且随着模型变大占比继续上升；Q/K/V 投影占比也上升；QKᵀ、Attn @ V 和 LM head 的占比随模型变大而下降**。如果把上下文长度增大到 16K，attention 的 `S²` 项会显著变大，这个趋势会反过来。

#### (e) 上下文从 1,024 扩展到 16,384

```text
V = 50,257
L = 48
d_model = 1,600
d_ff = 4,288
```

把 context length 从 `S=1,024` 增加到 `S=16,384`。

#### 总 FLOPs 变化

| 项目 | S=1,024 | S=16,384 | 倍数 |
|---|---|---|---|
| Q/K/V 投影 | 754.98 GFLOPs | 12.08 TFLOPs | 16× |
| Output projection | 251.66 GFLOPs | 4.03 TFLOPs | 16× |
| QKᵀ | 161.06 GFLOPs | 41.23 TFLOPs | 256× |
| Attn @ V | 161.06 GFLOPs | 41.23 TFLOPs | 256× |
| SwiGLU | 2,023.33 GFLOPs | 32.37 TFLOPs | 16× |
| LM head | 164.68 GFLOPs | 2.63 TFLOPs | 16× |
| **总计** | **3.52 TFLOPs** | **133.58 TFLOPs** | **37.98×** |

所以总 FLOPs 大约从：

```text
3.52 TFLOPs
```

增加到：

```text
133.58 TFLOPs
```

约 **38 倍**，不是 16 倍，因为 attention 的 `QKᵀ` 和 `Attn @ V` 是 `O(S²)`。

#### 相对贡献变化

| 组件 | S=1,024 占比 | S=16,384 占比 |
|---|---|---|
| Q/K/V 投影 | 21.47% | 9.04% |
| Output projection | 7.16% | 3.01% |
| QKᵀ | 4.58% | 30.87% |
| Attn @ V | 4.58% | 30.87% |
| SwiGLU | 57.53% | 24.24% |
| LM head | 4.68% | 1.97% |
| **Attention 合计** | **9.16%** | **61.73%** |

趋势非常明显：

- **QKᵀ 和 Attn @ V 从约 9.16% 上升到 61.73%**，成为绝对主导；
- **SwiGLU/FFN 从约 57.53% 下降到 24.24%**；
- QKV、output projection 和 LM head 的占比都被显著稀释。

#### 一句话回答

上下文长度从 1,024 增加到 16,384 时，GPT-2 XL 单次前向 FLOPs 从约 3.52 TFLOPs 增至约 133.58 TFLOPs（约 38 倍），其中投影、FFN 和 LM head 线性增长 16 倍，而 attention 的 QKᵀ 与 Attn @ V 按平方增长 256 倍，使其占比从约 9% 升至约 62%，SwiGLU 则从约 58% 降至约 24%。


## 4. Training components

实现路径：

| Problem | 文件 | 说明 |
|---|---|---|
| cross_entropy | `cs336_basics/loss.py` | log-sum-exp + gather target，返回 batch 平均 |
| adamw | `cs336_basics/optimizer.py` | `state` 保存 m/v；加入 weight decay 和 bias correction |
| learning_rate_schedule | `cs336_basics/optimizer.py` | warmup + cosine + post-annealing |
| gradient_clipping | `cs336_basics/optimizer.py` | 全局 L2 norm 裁剪，eps=1e-6 |
| data_loading | `cs336_basics/data.py` | memmap 上随机采样 `(x, y)`，`y` 是右移一位 |
| checkpointing | `cs336_basics/utils.py` | 保存/恢复 model、optimizer、iteration |
| training_together | `cs336_basics/train.py` | CLI、memmap、日志、验证、checkpoint、resume |

### Problem (cross_entropy)

**题干（中文）**：实现交叉熵损失，输入预测 logits 和 next-token targets，计算 `-log softmax(logits)[target]`。要求减去最大值、避免不必要的 log/exp、支持任意 batch 维度并返回 batch 平均。

`cross_entropy(logits, targets)`：

- 先减去 logits 最大值，避免 `exp` 溢出；
- 用 `logsumexp` 形式计算 `-log softmax`，避免显式构造 softmax；
- 支持任意 leading batch 维度，返回所有 token 的平均 loss。

`tests/test_nn_utils.py::test_cross_entropy` 通过。

### Problem (adamw)

**题干（中文）**：实现 AdamW 优化器，继承 `torch.optim.Optimizer`；支持学习率、`betas`、`eps` 和 weight decay，并用 `self.state` 保存每个参数的 first/second moment 估计；实现需要通过 AdamW 测试。

`AdamW` 继承 `torch.optim.Optimizer`，每个参数维护：

```text
m: 一阶矩
v: 二阶矩
```

每一步执行 decoupled weight decay、bias correction 和参数更新；支持 `betas`、`eps`、`weight_decay`。`tests/test_optimizer.py::test_adamw` 通过。

### Problem (learning_rate_schedule)

**题干（中文）**：实现带 warmup 的 cosine 学习率 schedule。输入当前 step `t`、最大/最小学习率、warmup 步数 `Tw` 和 cosine 终止步数 `Tc`，按题目公式返回 `t` 时刻的学习率；然后通过 schedule 测试。

`cos_lr_schedule(step, max_lr, min_lr, warmup_iters, cosine_iters)`：

```text
t < warmup:       lr = t / warmup * max_lr
warmup <= t <= Tc: lr = min_lr
                    + 0.5 * (1 + cos((t-warmup)/(Tc-warmup)*pi))
                      * (max_lr - min_lr)
t > Tc:           lr = min_lr
```

`tests/test_optimizer.py::test_get_lr_cosine_schedule` 通过。

### Problem (gradient_clipping)

**题干（中文）**：实现梯度裁剪。输入参数列表和最大 L2 norm `M`，计算所有参数梯度的全局 L2 norm；若超过 `M`，用 `M/(norm+eps)` 就地缩放梯度，`eps=1e-6`；通过梯度裁剪测试。

`gradient_clipping(params, max_norm)` 先累加所有参数梯度的平方和，得到全局 L2 norm；若超过 `max_norm`，按 `max_norm / (norm + 1e-6)` 就地缩放所有梯度。`tests/test_nn_utils.py::test_gradient_clipping` 通过。

### Problem (data_loading)

**题干（中文）**：实现 data loader。输入 NumPy token 数组、batch size、context length 和 device string，随机采样 `(input, target)` 两个形状为 `(B, S)` 的 tensor；target 是 input 右移一位，两个 tensor 都要放在指定 device 上；通过 data loading 测试。

`get_batch(x, batch_size, context_length, device)`：

- 使用 `torch.randint` 在 `[0, len(x)-context_length-1]` 内随机采样起点；
- 输入是 `x[start:start+context_length]`，目标是右移一位的 `x[start+1:start+context_length+1]`；
- 用 `torch.as_tensor` 搬到指定 device，返回两个 `(B, S)` 的 long tensor；
- 训练数据通过 `np.load(..., mmap_mode="r")` 读取，避免把大文件全部载入内存。

`tests/test_data.py::test_get_batch` 通过。

### Problem (checkpointing)

**题干（中文）**：实现 `save_checkpoint(model, optimizer, iteration, out)` 和 `load_checkpoint(src, model, optimizer)`。前者保存模型、优化器和 iteration，后者恢复它们并返回 iteration；支持路径和 file-like object，并通过 checkpointing 测试。

`save_checkpoint(model, optimizer, iteration, out)` 保存：

```python
{
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "iteration": iteration,
}
```

`load_checkpoint(src, model, optimizer)` 恢复三者并返回 iteration。支持路径和 file-like object；训练脚本可通过 `--resume` 恢复。`tests/test_serialization.py::test_checkpointing` 通过。

### Problem (training_together)

**题干（中文）**：把前面的组件组装成可运行训练脚本，训练用户提供的语言模型数据。至少支持：配置模型/优化器超参数、用 `np.memmap` 加载大训练/验证集、保存用户指定路径的 checkpoint、周期性记录训练/验证 loss。

`cs336_basics/train.py` 提供完整训练脚本：

- 模型、优化器、batch、context、步数、warmup、cosine、grad clip、seed 等均为 CLI 参数；
- 训练/验证数据用 `np.load(..., mmap_mode="r")`；
- 每 `log_interval` 记录 train loss，每 `eval_interval` 记录 validation loss/perplexity；
- 周期性保存 `checkpoint.pt`，支持 `--resume`；
- 输出 `config.json`、`metrics.jsonl`、`summary.json`；
- 支持 `--norm`、`--no-position-embedding`、`--ffn` 消融开关。


### Problem (learning_rate_tuning)

**题干（中文）**：运行题目中的 toy SGD 例子，分别使用 `lr=1e1`、`1e2`、`1e3`，训练 10 次。观察每个学习率下 loss 是衰减更快、衰减更慢，还是发散（loss 上升）？

使用 toy SGD 例子（平方 loss，`10×10` 参数）按题目要求跑 10 次，一次运行的结果为：

```text
lr = 1e1:  loss 26.27 → 0.473
lr = 1e2:  loss 26.27 → 26.27
lr = 1e3:  loss 26.27 → 2.74e24
```

解释：

- `lr=1e1` 的 loss 快速下降，收敛稳定；
- `lr=1e2` 的 loss 基本不下降，说明步长过大，在极小值附近震荡，无法有效收敛；
- `lr=1e3` 的 loss 爆炸到约 `2.7e24`，属于发散。

因此学习率过小会收敛慢，过大会震荡或发散；实际训练需要针对模型和 batch 重新调参。

### Problem (adamw_accounting)

**题干（中文）**：

(a) 计算运行 AdamW 的峰值内存，分解参数、激活、梯度和优化器状态，用 batch size 和模型超参数表示；假设 `d_ff=8/3*d_model`。

(b) 对 GPT-2 XL 实例化，得到只依赖 batch size 的表达式，并求 80GB 内存下最大 batch size。

(c) 运行一步 AdamW 需要多少 FLOPs？

(d) 假设 H100 峰值 495 TFLOPS、达到 50% MFU、GPT-2 XL 训练 400K steps、batch=1024，且 backward FLOPs 是 forward 的 2 倍，训练需要多少小时？
这版 PDF 的 `adamw_accounting` 实际只有 (a)–(d) 四小问，下面按这四问回答，并说明 activation 的统计口径。

先定义：

```text
B = batch_size
S = context_length
L = num_layers
d = d_model
H = num_heads
V = vocab_size
d_ff = 8/3 × d_model
A = B × S
```

---

#### (a) AdamW 峰值内存

##### 1. 参数、梯度、优化器状态

参数量：

```text
P = 2 V d
    + L × (4 d² + 3 d d_ff + 2 d)
    + d
```

其中：

- token embedding + LM head：`2 V d`
- 每层 attention：`4 d²`
- 每层 SwiGLU：`3 d d_ff`
- 每层两个 RMSNorm：`2 d`
- final RMSNorm：`d`

float32 下：

```text
parameters:       4P bytes
gradients:        4P bytes
AdamW m 和 v:     8P bytes
```

所以参数相关总内存：

```text
16P bytes
```

##### 2. Activation memory

按“每个列出的算子保存一份输出 activation，不额外计算 residual 输出”的口径：

每个 Transformer block 保存：

| 组件 | activation 元素数 |
|---|---|
| 两个 RMSNorm 输出 | `2 A d` |
| Q/K/V 投影输出 | `3 A d` |
| QKᵀ | `A H S` |
| softmax 输出 | `A H S` |
| attention 加权输出 | `A d` |
| attention output projection | `A d` |
| W1、W3 输出 | `2 A d_ff` |
| SiLU(gate) 输出 | `A d_ff` |
| element-wise product | `A d_ff` |
| W2 输出 | `A d` |

每个 block：

```text
A × (8 d + 4 d_ff + 2 H S)
```

额外还有：

```text
final RMSNorm:       A d
logits:              A V
cross-entropy:       A V
```

所以 activation 总元素数为：

```text
A × [
    L × (8d + 4d_ff + 2HS)
    + d
    + 2V
]
```

换成字节：

```text
4 A × [
    L × (8d + 4d_ff + 2HS)
    + d
    + 2V
]
```

##### 3. 总内存

```text
PeakMemory
= 16P
+ 4 A × [
    L(8d + 4d_ff + 2HS)
    + d
    + 2V
]
```

如果把每个 block 的两个 residual 输出也算进去，每个 block 再加 `2Ad`；对下面的最大 batch size 结论没有影响。

---

#### (b) GPT-2 XL 的 batch size

GPT-2 XL 配置：

```text
V = 50,257
S = 1,024
L = 48
d = 1,600
H = 25
d_ff = 4,288
```

##### 参数量

```text
P = 1,640,452,800
```

参数相关内存：

```text
parameters:  6.56 GB
gradients:   6.56 GB
m + v:      13.12 GB
----------------------
合计:        26.25 GB
```

##### Activation memory

按上面的口径：

```text
每个 batch 元素 activation ≈ 16.37 GB
```

所以总内存近似为：

```text
PeakMemory(B) ≈ 26.25 GB + 16.37 GB × B
```

80GB 限制下：

```text
B = 3:
  26.25 + 16.37 × 3 ≈ 75.37 GB  ✅

B = 4:
  26.25 + 16.37 × 4 ≈ 91.74 GB  ❌
```

因此：

```text
最大 batch size = 3
```

即大约：

```text
3 × 1024 = 3072 tokens / step
```

如果使用 80GiB 并且把 residual 也算进去，结论仍然是 `B_max = 3`。

---

#### (c) AdamW 一步的 FLOPs

按每个参数的一次更新逐项计数：

| 操作 | FLOPs / 参数 |
|---|---|
| weight decay：`p *= (1 - lr·wd)` | 1 |
| `m = β1m + (1-β1)g` | 3 |
| `v = β2v + (1-β2)g²` | 4 |
| `p -= step_size · m/(sqrt(v)+eps)` | 5 |

合计：

```text
13P FLOPs
```

即：

```text
AdamW FLOPs ≈ 13P = O(P)
```

有些实现会把若干乘加融合，或忽略 weight decay，常见估计在 `10P–15P` 之间；数量级都是 `O(P)`。

GPT-2 XL：

```text
13 × 1,640,452,800
≈ 21.3 GFLOPs / optimizer step
```

相对于 forward/backward 的 TFLOPs 级别，AdamW 的计算几乎可以忽略。

---

#### (d) 单张 H100、50% MFU 的训练时间

GPT-2 XL 单个样本的一次 forward：

```text
3.5168 TFLOPs
```

batch size = 1024，所以每步 forward：

```text
1024 × 3.5168 TFLOPs
≈ 3.601 PFLOPs
```

backward 是 forward 的 2 倍，因此每步 forward + backward：

```text
3 × 3.601 PFLOPs
≈ 10.803 PFLOPs / step
```

400K steps：

```text
400,000 × 10.803 PFLOPs
≈ 4.321 × 10^21 FLOPs
```

H100 峰值 495 TFLOPS，50% MFU：

```text
有效算力 = 495 × 0.5 = 247.5 TFLOPS
```

训练时间：

```text
4.321 × 10^21 / 247.5 × 10^12
≈ 1.746 × 10^7 s
≈ 4,850 小时
≈ 202 天
```

所以答案约为：

```text
约 4.85 × 10^3 小时，约 202 天
```

如果用常见的 `6ND` 估算：

```text
D = 400,000 × 1024 × 1024
  = 4.194 × 10^11 tokens
6ND ≈ 4.13 × 10^21 FLOPs
```

得到约 `4,636 小时 ≈ 193 天`，和精确按架构计算的 `~202 天` 很接近。

---

#### 汇总

| 问题 | 答案 |
|---|---|
| (a) | `Peak = 16P + 4BS[L(8d+4d_ff+2HS)+d+2V]`，其中 `P=2Vd+L(4d²+3dd_ff+2d)+d` |
| (b) | `Peak(B) ≈ 26.25 + 16.37B GB`；80GB 下 `B_max = 3` |
| (c) | AdamW 约 `13P` FLOPs，即 `O(P)`；XL 约 `21.3 GFLOPs/step` |
| (d) | 单张 H100、50% MFU、400K steps、batch 1024 约 `4,850 小时 ≈ 202 天` |

## 5. Experiments

### Problem (experiment_log)

**题干（中文）**：为训练和评估代码建立实验记录基础设施，能够按梯度步数和 wall-clock 时间追踪 loss 曲线；提交日志代码和实验记录文档。

实验日志位于 `try/experiment_log.md`；每次训练输出：

```text
runs/<experiment>/
  config.json       # 完整超参数
  metrics.jsonl     # step/train_loss/val_loss/ppl/lr/tokens/wall_clock
  summary.json      # final loss、ppl、wall-clock
  checkpoint.pt     # model + optimizer + iteration
  train.log         # stdout
```

`metrics.jsonl` 每条记录带 `event=train/eval/final`、`step`、`tokens_seen`、`lr`、`wall_clock_s`，因此可以分别画 train/val loss 随 step 或 wall-clock 的曲线。

### Problem (learning_rate)

**题干（中文）**：

(a) 在 TinyStories 上做学习率 sweep，报告最终 loss（若发散也要注明），解释搜索策略，并提交不同学习率的 loss 曲线。还需要得到一个 TinyStories per-token validation loss ≤ 1.45 的模型。

(b) 经验说法是“最佳学习率在稳定边缘（edge of stability）”。研究学习率发散点与最佳学习率的关系，提交包含至少一个发散 run 的学习曲线，并分析它与收敛速度的关系。

搜索策略：固定模型和 batch=32，使用余弦 schedule + 2K warmup，做几何级数学习率 sweep，训练 40K steps。结果：

| lr | final val loss | val ppl | wall-clock |
|---|---|---|---|
| 1e-4 | 1.6275 | 5.09 | 0.67 h |
| 3e-4 | 1.4614 | 4.31 | 0.66 h |
| 6e-4（baseline） | 1.4158 | 4.12 | 0.66 h |
| **1e-3** | **1.3955** | **4.04** | 0.66 h |
| 3e-3 | 1.4082 | 4.09 | 0.66 h |
| 1e-2 | 1.5083 | 4.52 | 0.66 h |

(a) 最佳学习率是 `1e-3`，final val loss `1.3955`，满足 ≤1.45 的要求。`1e-4` 明显欠拟合，`1e-2` 虽然还没有发散但已经明显变差。

(b) 本 sweep 到 `1e-2` 为止没有出现 NaN/Inf，因此没有找到真正的 divergence 点；`1e-2` 只是“过大但稳定”。所以不能声称最佳点严格位于 stability edge。若要验证 edge-of-stability，需要继续测试 `3e-2`、`1e-1`、`3e-1`，并记录第一个 loss 爆炸的学习率；本轮没有做这些更高学习率的 run。

### Problem (batch_size_experiment)

**题干（中文）**：将 batch size 从 1 变化到 GPU 显存上限，至少测试 64、128 等常见设置；提交不同 batch size 的学习曲线，必要时重新优化学习率，并用几句话讨论 batch size 对训练的影响。

固定 `lr=1e-3` 和 token 预算 `40,960,000`，通过调整 steps 保持总 token 数固定；batch=1 时 step 数最多。

| batch | steps | tokens | val loss | val ppl | wall-clock |
|---|---|---|---|---|---|
| 1 | 160,000 | 40.96M | 2.2440 | 9.43 | 2.62 h |
| 8 | 20,000 | 40.96M | 1.7621 | 5.82 | 0.31 h |
| 16 | 10,000 | 40.96M | 1.7141 | 5.55 | 0.17 h |
| **32** | **5,000** | **40.96M** | **1.6904** | **5.42** | **0.08 h** |
| 64 | 2,500 | 40.96M | 1.7134 | 5.55 | 0.07 h |
| 128 | 1,250 | 40.96M | 1.7784 | 5.92 | 0.07 h |
| 256 | 625 | 40.96M | 1.9157 | 6.79 | 0.07 h |

结论：

- batch=1 的每步开销和 40.96M token 的 step 数都最大，wall-clock 远慢于其他设置；小 batch 的梯度噪声也更大。
- 在固定 token 预算下，`batch=32` 的 final loss 最好；继续增大 batch 会减少参数更新次数，64/128/256 反而变差。
- 本轮没有为每个 batch 重新调 lr，全部使用 `1e-3`；因此这是“同一 lr 下 batch 的影响”，不是每个 batch 各自最优的结论。

---

### Problem (decoding)

**题干（中文）**：实现语言模型解码函数：接收用户 prompt，生成 completion 直到 `<|endoftext|>` 或达到最大 token 数；支持 temperature 和 top-p（nucleus）采样。

实现位于 `cs336_basics/decoding.py`：

- `generate(model, tokenizer, prompt, max_new_tokens, temperature, top_p, eos_token)`；
- temperature=0 时贪心，否则用 temperature-scaled softmax；
- top-p（nucleus）先按概率降序排序，保留累计概率刚好达到 p 的最小集合，再重新归一化；
- 每次只把最近 `context_length` 个 token 送入模型；
- 遇到 `<|endoftext|>` 停止，EOS 本身不写入输出文本。

### Problem (layer_norm_ablation)

**题干（中文）**：移除 Transformer 中所有 RMSNorm 并训练。在之前的最佳学习率下会发生什么？降低学习率能否恢复稳定？提交去掉 RMSNorm 和最佳学习率 baseline 的学习曲线，并评论 RMSNorm 的影响。

去掉 block 内所有 RMSNorm 和最终 `ln_final`，在同一 `lr=1e-3` 下训练 40K steps：

| 指标 | baseline | no-rmsnorm |
|---|---|---|
| final val loss | 1.3955 | 1.4221 |
| final val ppl | 4.04 | 4.15 |
| parameters | 22,696,448 | 22,691,840 |
| wall-clock | 0.66 h | 0.58 h |

结论：本次没有出现 NaN/Inf 或明显发散，但 final loss 变差约 0.027。说明 RMSNorm 在本设置下主要影响优化质量，而不是“能不能开始训练”。没有额外跑更低学习率的 no-RMSNorm；若 loss 出现不稳定，需要降低 lr 再验证。

### Problem (pre_norm_ablation)

**题干（中文）**：把 pre-norm Transformer 改成 post-norm 并训练，和 pre-norm baseline 比较学习曲线，说明 layer normalization 位置的重要性。

实现 post-norm：

```text
z = RMSNorm(x + MHA(x))
y = RMSNorm(z + FFN(z))
```

| 指标 | pre-norm baseline | post-norm |
|---|---|---|
| final val loss | 1.3955 | 1.4057 |
| final val ppl | 4.04 | 4.08 |
| wall-clock | 0.66 h | 0.66 h |

post-norm 略差约 0.010；差距接近 validation 采样噪声，但没有明显崩坏。pre-norm 仍略优。

### Problem (no_pos_emb)

**题干（中文）**：从使用 RoPE 的 Transformer 中移除位置编码（NoPE），比较 RoPE 和 NoPE 的学习曲线，观察位置信息对语言建模的影响。

关闭 RoPE（NoPE），其余不变：

| 指标 | RoPE baseline | NoPE |
|---|---|---|
| final val loss | 1.3955 | 1.4555 |
| final val ppl | 4.04 | 4.29 |
| wall-clock | 0.66 h | 0.60 h |

NoPE 退化约 0.060，是四个消融中最大的。小模型/40K steps 下，causal mask 提供的位置信息不足以完全替代 RoPE。

### Problem (swiglu_ablation)

**题干（中文）**：比较 SwiGLU FFN 和无门控 SiLU FFN。SiLU 版本使用 `W2(SiLU(W1x))`，并设 `d_ff=4*d_model` 以近似匹配 SwiGLU 的参数量；提交学习曲线并讨论 gate 的作用。

将 SwiGLU 换成无门控 SiLU：

```text
FFN_SiLU(x) = W2(SiLU(W1x))
```

为近似匹配参数量，`d_ff = 4*d_model = 2048`。

| 指标 | SwiGLU baseline | SiLU FFN |
|---|---|---|
| final val loss | 1.3955 | 1.4119 |
| final val ppl | 4.04 | 4.10 |
| parameters | 22,696,448 | 22,827,520 |
| wall-clock | 0.66 h | 0.63 h |

SwiGLU 略好约 0.016；gate 带来的收益存在，但在这个小模型和 40K steps 下不算大。参数量增加来自 `d_ff=2048` 的取整。

### Problem (main_experiment)

**题干（中文）**：在 OpenWebText 上训练与 TinyStories 相同架构、相同总训练迭代数的语言模型。它会表现如何？提交学习曲线，解释与 TinyStories loss 的差异；再提交 OWT 生成文本，评价 fluency，并解释为什么相同模型和计算预算下输出质量更差。

OpenWebText 使用 32K BPE；模型结构和 TinyStories 相同，但词表从 10K 变为 32K，参数量为 45,224,448。所有候选训练 40K steps、warmup 2K、cosine 40K、seed 42。

| experiment | lr | batch | tokens | final val loss | final ppl | wall-clock |
|---|---|---|---|---|---|---|
| `owt-lr3e-4-bs32` | 3e-4 | 32 | 327.68M | 4.2417 | 69.53 | 0.92 h |
| `owt-lr1e-3-bs32` | 1e-3 | 32 | 327.68M | 4.1192 | 61.51 | 0.82 h |
| `owt-lr3e-3-bs32` | 3e-3 | 32 | 327.68M | 4.1312 | 62.25 | 0.82 h |
| `owt-lr1e-3-bs64` | 1e-3 | 64 | 655.36M | **3.9410** | **51.47** | 1.54 h |

结论：

- 在 batch=32 下，`lr=1e-3` 最好；`3e-3` 略差但没有发散，`3e-4` 欠拟合。
- `lr=1e-3 + batch=64` 的最终 loss 最低，但它在 40K steps 内处理了 655.36M tokens，是两倍计算量，不是与 TinyStories 同等预算的公平比较。
- 若严格保持与 TinyStories 相同的 327.68M tokens，应选 `owt-lr1e-3-bs32`，final loss `4.1192`；若只要求 same 40K iterations 并允许重新调 batch，则可选 `owt-lr1e-3-bs64`，final loss `3.9410`。
- OWT 的 loss 远高于 TinyStories，但两者词表不同（32K vs 10K）；per-token loss 不能直接横向比较，转换为 bits/byte 会更公平。OWT 文本更难、更嘈杂，且模型容量有限。
补充：把 loss 换算成 bits/byte 更容易跨 tokenizer 比较：

```text
TinyStories: 1.3955 / 3.9933 / ln(2) ≈ 0.50 bits/byte
OWT (bs32): 4.1192 / 4.2250 / ln(2) ≈ 1.41 bits/byte
```

即使这样换算，OWT 仍明显更差，说明差距不只是 tokenizer 造成的，而是数据分布和任务难度本身更高。

所有 OWT run 均稳定训练，没有出现 NaN 或明显发散。

### Problem (leaderboard)

**题干（中文）**：在 leaderboard 规则下，用最多 45 分钟 B200 训练时间、仅使用提供的 OpenWebText 训练数据，尽量降低 validation loss；提交最终 loss、wall-clock 小于 45 分钟的曲线和修改说明。该题本轮按用户要求跳过。

按要求跳过 7.5 leaderboard：没有提交 leaderboard，也没有针对 45 分钟限制做额外架构修改。


### Problem (generate)

**题干（中文）**：使用实现的 decoder 和训练好的 checkpoint 生成文本。可以调整 temperature、top-p 等参数以获得更流畅的输出。提交至少 256 个 token 的文本（或直到第一个 `<|endoftext|>`），并简要评论 fluency，以及至少两个影响输出质量的因素。

#### TinyStories 生成示例

使用验证 loss 最好的 `runs/lr-1e-3/checkpoint.pt`（val loss = 1.3955）。Prompt 没有固定要求；TinyStories 是儿童故事语料，因此选择一个分布内的故事开头：

```text
Once upon a time
```

解码参数：

```text
temperature = 0.8
top_p = 0.95
max_new_tokens = 256
seed = 42
```

模型在第一个 `<|endoftext|>` 处停止，生成了约 159 个 token：

```text
Once upon a time, there was a little girl named Lucy. She was three years old and very curious. One day, she wanted to go to the park with her mom and dad.
So, Lucy went to the park and saw a big pond. She was so excited and jumped out of the water.
As Lucy was playing, she saw a boy with a big stick. He asked her to take the stick and stand up straight.
Lucy was so surprised when she saw him that she said "Hi! Can I please take the stick?"
The boy nodded and said "Sure! Here you go!"
Lucy was so happy that she jumped up and down. She thanked the boy for the fun day and went home with her mom.
The End.
```

简要评价：输出保持了 TinyStories 的简单叙事结构和对话形式，语法整体通顺；但局部语义有跳跃，例如“在公园看到池塘”后紧接着“从水里跳出来”，说明小模型的长期一致性仍然有限。影响生成质量的因素包括 temperature 和 top-p（越低越保守、越高越容易产生不连贯内容）、prompt 是否属于训练分布、checkpoint 的训练 token 数和模型容量，以及上下文窗口长度。完整生成记录见 `cs336_basics/generation_sample.md`。


#### OpenWebText 生成示例

使用与 TinyStories 相同 token 预算的 OWT checkpoint：

```text
checkpoint: runs/owt-lr1e-3-bs32/checkpoint.pt
prompt: Baseball Prospectus director of technology Harry Pavlidis took a risk when he hired Jonathan Judge.
temperature: 0.8
top_p: 0.95
max_new_tokens: 256
seed: 42
```

生成文本（正好生成 256 个 token，未遇到 EOS）：

```text
Baseball Prospectus director of technology Harry Pavlidis took a risk when he hired Jonathan Judge. After he was put into the job, Christopher would become a San Francisco lawyer.

The agency is known for its alleged work to be an internal investigation into the San Francisco Police Department, which has examined the case for example, and it claims that the FBI engaged in criminal activity involving one of its officers, "in a particular situation" in the case.

The FBI's 2017 investigation has also revealed that the FBI has alleged private email campaigns that include a "error" named after former FBI Director James Comey.

Hiring a post in January, the FBI is forced to fired FBI Director James Comey.

The FBI has also found secret private email accounts of the FBI's private email conversations with other people in the public.

The FBI's own attorney general has worked on the FBI's website and has been looking for a new information.

Hiring a personal email address at the FBI, President George W. Bush and his wife, who are both working on a company that is engaged in a police investigation and is working with the FBI to determine whether they are "ten examples of hacking."

The FBI is now a law firm that includes the FBI, FBI, FBI, FBI, FBI, FBI, FBI, FBI, FBI, FBI
```

生成记录见 `cs336_basics/owt_generation_sample.md`。

fluency 评价：开头一段还能延续新闻/政治报道的文体，但很快退化为重复的“FBI”句子、语法错误和事实拼接，整体流畅度明显低于 TinyStories 样例。

为什么相同模型和计算预算下 OWT 更差：

1. **数据分布更难**：TinyStories 是词汇和叙事结构高度重复的儿童故事；OWT 是开放网页文本，主题、专有名词、句法和噪声都复杂得多。
2. **词表不同**：OWT 使用 32K BPE，TinyStories 使用 10K；per-token loss 不能直接比较，且 32K 词表需要更多 embedding/LM head 参数，模型容量被词表占用。
3. **模型容量有限**：约 45M 参数的模型不足以拟合 OWT 的长尾知识；在相同 40K steps 下，OWT 的有效训练信号更稀疏。
4. **解码参数**：temperature/top-p 会让小模型更容易进入重复循环；即使降低 temperature，也只能减少随机性，不能补足模型知识。
5. **计算预算相同不等于任务难度相同**：TinyStories 的 loss 可以很低，但 OWT 的 entropy 和长尾更高，相同 token 预算不足以达到同样的 fluency。

