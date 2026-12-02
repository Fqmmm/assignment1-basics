import torch
import numpy as np
import numpy.typing as npt

def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(dataset)
    max_start = n - context_length
    starts = np.random.randint(0, max_start, size=batch_size)
    offsets = np.arange(context_length)
    x = torch.as_tensor(
        dataset[starts[:, None] + offsets],
        dtype=torch.long,
        device=device,
    )
    y = torch.as_tensor(
        dataset[starts[:, None] + offsets + 1],
        dtype=torch.long,
        device=device,
    )
    return x, y