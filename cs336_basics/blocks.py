import torch
import torch.nn as nn
import math
from typing import Literal
from einops import einsum, rearrange
from jaxtyping import *

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int, 
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        self._init_weights()
        
    def _init_weights(self):
        sigma = math.sqrt((2.0 / (self.in_features + self.out_features)))
        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, device=self.device, dtype=self.dtype)
        )
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=sigma,
            a=-3.0 * sigma,
            b=3.0 * sigma,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(
            x, self.weight,
            "... d_in, d_out d_in -> ... d_out"
        )


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self._init_embedding_matrix()

    def _init_embedding_matrix(self):
        self.weight = nn.Parameter(
            torch.empty(self.num_embeddings, self.embedding_dim, device=self.device, dtype=self.dtype)
        )
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=1.0,
            a=-3.0,
            b=3.0,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self, 
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )   # pdf里是gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        denominator = torch.sqrt(
            torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps
        )
        out = x * self.weight / denominator
        return out.to(in_dtype)


class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.silu = SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.silu(self.w1(x)) * self.w3(x))


class SiLUFFN(nn.Module):
    """不带门控的 SiLU feed-forward：W2(SiLU(W1(x)))。"""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.silu = SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.silu(self.w1(x)))



class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError("RoPE 的 d_k 必须是偶数")

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # 每个二维 pair 的角频率：theta^(-2k/d_k)，k = 0, ..., d_k/2-1
        k = torch.arange(0, d_k, 2, dtype=torch.float32, device=device)
        inv_freq = torch.pow(theta, -k / d_k)

        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]

        # 只缓存 cos/sin 表，不缓存 d_k × d_k 的完整旋转矩阵
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        # 按相邻的二维 pair 拆分：(0,1), (2,3), ...
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        positions = token_positions.to(device=x.device)
        cos = self.cos[positions].to(dtype=x.dtype)
        sin = self.sin[positions].to(dtype=x.dtype)

        # 将位置索引的形状对齐到 x 的 leading dimensions。
        # 例如 x=(B,H,S,D) 且 positions=(S,) 时，cos 会变成 (1,1,S,D/2)。
        pos_leading = token_positions.shape[:-1]
        target_leading = x_even.shape[:-1]
        if len(pos_leading) > len(target_leading) - 1:
            raise ValueError("token_positions 的 batch 维度多于 x")

        broadcast_shape = (
            pos_leading
            + (1,) * (len(target_leading) - len(pos_leading) - 1)
            + (token_positions.shape[-1],)
        )
        cos = cos.reshape(broadcast_shape + (self.d_k // 2,))
        sin = sin.reshape(broadcast_shape + (self.d_k // 2,))

        out = torch.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out


class Softmax(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        max_val = torch.amax(x, dim=dim, keepdim=True)
        shifted_val = x - max_val
        exp_val = torch.exp(shifted_val)
        out = exp_val / torch.sum(exp_val, dim=dim, keepdim=True)
        return out


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.softmax = Softmax()

    def forward(
        self,
        Q: Float[torch.Tensor, " ... num_queries d_k"],
        K: Float[torch.Tensor, " ... num_keys d_k"],
        V: Float[torch.Tensor, " ... num_keys d_v"],
        mask: Bool[torch.Tensor, " ... num_queries num_keys"] | None = None,
    ) -> Float[torch.Tensor, " ... num_queries d_v"]:
        d_k = Q.shape[-1]
        scores = einsum(
            Q, K,
            "... num_queries d_k, ... num_keys d_k -> ... num_queries num_keys"
        )
        scores = scores / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        scores = self.softmax(scores, dim=-1)
        out = einsum(
            scores, V,
            "... num_queries num_keys, ... num_keys d_v -> ... num_queries d_v"
        )
        return out


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        use_position_embedding: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.use_position_embedding = use_position_embedding

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.attention = ScaledDotProductAttention()

        if use_position_embedding and theta is not None:
            self.rope = RoPE(
                theta=theta,
                d_k=self.d_head,
                max_seq_len=max_seq_len,
                device=device,
            )
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None
    ):
        seq_len = x.shape[-2]

        q = rearrange(
            self.q_proj(x),
            "... seq (h d) -> ... h seq d",
            h=self.num_heads,
        )
        k = rearrange(
            self.k_proj(x),
            "... seq (h d) -> ... h seq d",
            h=self.num_heads,
        )
        v = rearrange(
            self.v_proj(x),
            "... seq (h d) -> ... h seq d",
            h=self.num_heads,
        )

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(
                    seq_len,
                    device=x.device,
                )
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        mask = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
        )

        out = self.attention(q, k, v, mask)

        out = rearrange(
            out,
            "... h seq d -> ... seq (h d)",
        )

        return self.output_proj(out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm: Literal["pre_norm", "post_norm", "no_norm"] = "pre_norm",
        use_position_embedding: bool = True,
        ffn: Literal["swiglu", "silu"] = "swiglu",
    ):
        super().__init__()
        if norm not in ("pre_norm", "post_norm", "no_norm"):
            raise ValueError(f"未知的 norm 类型: {norm}")
        if ffn not in ("swiglu", "silu"):
            raise ValueError(f"未知的 ffn 类型: {ffn}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.norm_type = norm
        self.use_position_embedding = use_position_embedding
        self.ffn_type = ffn

        # no_norm 时完全不创建 RMSNorm 参数。
        if norm == "no_norm":
            self.ln1 = None
            self.ln2 = None
        else:
            self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
            self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)

        self.attn = MultiHeadSelfAttention(
            d_model,
            num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            use_position_embedding=use_position_embedding,
            device=device,
            dtype=dtype,
        )
        if ffn == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        else:
            self.ffn = SiLUFFN(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.norm_type == "pre_norm":
            x = x + self.attn(self.ln1(x), token_positions)
            x = x + self.ffn(self.ln2(x))
        elif self.norm_type == "post_norm":
            x = self.ln1(x + self.attn(x, token_positions))
            x = self.ln2(x + self.ffn(x))
        else:
            # no_norm: 直接使用残差连接，不创建也不应用 RMSNorm。
            x = x + self.attn(x, token_positions)
            x = x + self.ffn(x)
        return x
    

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm: Literal["pre_norm", "post_norm", "no_norm"] = "pre_norm",
        use_position_embedding: bool = True,
        ffn: Literal["swiglu", "silu"] = "swiglu",
    ):
        super().__init__()
        if norm not in ("pre_norm", "post_norm", "no_norm"):
            raise ValueError(f"未知的 norm 类型: {norm}")
        if ffn not in ("swiglu", "silu"):
            raise ValueError(f"未知的 ffn 类型: {ffn}")

        self.context_length = context_length
        self.norm_type = norm
        self.use_position_embedding = use_position_embedding
        self.ffn_type = ffn
        self.token_embeddings = Embedding(
            vocab_size, d_model, device=device, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    context_length,
                    rope_theta,
                    device=device,
                    dtype=dtype,
                    norm=norm,
                    use_position_embedding=use_position_embedding,
                    ffn=ffn,
                )
                for _ in range(num_layers)
            ]
        )
        # no_norm 时连最后的 RMSNorm 也一起移除。
        if norm == "no_norm":
            self.ln_final = None
        else:
            self.ln_final = RMSNorm(
                d_model, device=device, dtype=dtype
            )
        self.lm_head = Linear(
            d_model, vocab_size, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(x)    # (batch_size, seq_len, d_model)
        token_positions = torch.arange(x.shape[-2], device=x.device)
        for layer in self.layers:
            x = layer(x, token_positions)
        if self.ln_final is not None:
            x = self.ln_final(x)
        return self.lm_head(x)