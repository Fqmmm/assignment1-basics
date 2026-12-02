import torch
from cs336_basics.blocks import Softmax
from jaxtyping import Float, Int

def cross_entropy(
    inputs: Float[torch.Tensor, "batch_size vocab_size"],
    targets: Int[torch.Tensor, "batch_size"]
) -> Float[torch.Tensor, ""]:
    max_logits = torch.amax(inputs, dim=-1, keepdim=True)
    shifted = inputs - max_logits
    log_sum_exp = torch.log(
        torch.exp(shifted).sum(dim=-1, keepdim=True)
    )
    log_probs = shifted - log_sum_exp
    # 取出 target 对应的 log probability
    target_log_probs = log_probs.gather(
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)
    return -target_log_probs.mean()