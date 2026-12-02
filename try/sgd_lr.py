import torch

def lr_test(lr):
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = torch.optim.SGD([weights], lr=lr)
    for t in range(100):
        opt.zero_grad()  # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean()  # Compute a scalar loss value.
        if t == 99:
            print(loss.cpu().item())
        loss.backward()  # Run backward pass, which computes gradients.
        opt.step()  # Run optimizer step.

lr_test(1e1)
print()
lr_test(1e2)
print()
lr_test(1e3)

