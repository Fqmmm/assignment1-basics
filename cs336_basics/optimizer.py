from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        
        defaults = {
            "lr": lr,
            "beta1": betas[0],
            "beta2": betas[1],
            "eps": eps,
            "weight_decay": weight_decay
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] 
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                # 如果是第一次见到这个参数
                # 就初始化状态
                if len(state) == 0:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                t = state["t"]
                m = state["m"]
                v = state["v"]

                g = p.grad.data
                lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p.data = p.data - lr * weight_decay * p.data
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * g * g
                p.data = p.data - lr_t * m / (torch.sqrt(v) + eps)

                state["t"] += 1
                state["m"] = m
                state["v"] = v
        return loss


def cos_lr_schedule(
    t: int,
    lr_max: float,
    lr_min: float,
    T_w: int,
    T_c: int
) -> float:
    if t < T_w:
        return t / T_w * lr_max
    elif t <= T_c:
        return (
            lr_min + 0.5 * (
                1 + math.cos(
                    (t - T_w) / (T_c - T_w) * math.pi
                )
            ) * (lr_max - lr_min)
        )
    else:
        return lr_min

import torch
from collections.abc import Iterable


@torch.no_grad()
def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
) -> None:
    params = [p for p in parameters if p.grad is not None]
    total_norm_sq = sum(
        p.grad.detach().pow(2).sum()
        for p in params
    )
    total_norm = total_norm_sq.sqrt()
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + 1e-6)
        for p in params:
            p.grad.detach().mul_(scale)


