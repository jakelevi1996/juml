import torch

def argmax_onehot(x: torch.Tensor, dim: int) -> torch.Tensor:
    am = x.argmax(dim)
    nc = x.shape[dim]
    dt = x.dtype
    return torch.nn.functional.one_hot(am, nc).to(dt)

def argmin_onehot(x: torch.Tensor, dim: int) -> torch.Tensor:
    am = x.argmin(dim)
    nc = x.shape[dim]
    dt = x.dtype
    return torch.nn.functional.one_hot(am, nc).to(dt)

def reg_lstsq(
    a_ni:   torch.Tensor,
    b_no:   torch.Tensor,
    reg:    float,
) -> torch.Tensor:
    ab_io = a_ni.mT @ b_no
    aa_ii = a_ni.mT @ a_ni
    aa_reg_ii = aa_ii + reg * torch.eye(*aa_ii.shape, device=aa_ii.device)
    x_io = torch.linalg.solve(aa_reg_ii, ab_io)
    return x_io
