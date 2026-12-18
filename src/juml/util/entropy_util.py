import torch

def softmax_cross_entropy_from_logits(
    y:      torch.Tensor,
    t:      torch.Tensor,
    dim:    int,
) -> torch.Tensor:
    return -(t * y).sum(dim) + y.logsumexp(dim)

def softmax_cross_entropy_from_probs(
    y:      torch.Tensor,
    t:      torch.Tensor,
    dim:    int,
) -> torch.Tensor:
    return -torch.xlogy(t, y).sum(dim)

def binary_cross_entropy_from_logits(
    y: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    return (
        + t * torch.nn.functional.softplus(-y)
        + (1 - t) * torch.nn.functional.softplus(y)
    )

def binary_cross_entropy_from_probs(
    y: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    return -torch.xlogy(t, y) - torch.xlogy(1 - t, 1 - y)

def entropy_binary(x: torch.Tensor) -> torch.Tensor:
    return -torch.xlogy(x, x) - torch.xlogy(1-x, 1-x)

def entropy_categorical(x: torch.Tensor, dim: int) -> torch.Tensor:
    return -torch.xlogy(x, x).sum(dim)

def kl_binary_from_logits(
    y: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    s = y.sigmoid()
    k = (
        + (s - t) * y
        + entropy_binary(s)
        - entropy_binary(t)
    )
    return k

def kl_categorical_from_logits(
    y:      torch.Tensor,
    t:      torch.Tensor,
    dim:    int,
) -> torch.Tensor:
    s = y.softmax(dim)
    k = (
        + ((s - t) * y).sum(dim)
        + entropy_categorical(s, dim)
        - entropy_categorical(t, dim)
    )
    return k
