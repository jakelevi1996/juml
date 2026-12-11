import torch

def safe_divide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(b != 0.0, a / b, 0.0)

def tensors_to_vector(*tensors: torch.Tensor) -> torch.Tensor:
    return torch.concat([x.flatten() for x in tensors])

def tensors_to_vector_info(
    *tensors: torch.Tensor,
) -> tuple[list[list[int]], list[int]]:
    shape_list = [list(x.shape) for x in tensors]
    numel_list = [x.numel() for x in tensors]
    return shape_list, numel_list

def vector_to_tensors(
    x:          torch.Tensor,
    shape_list: list[list[int]],
    numel_list: list[int],
) -> list[torch.Tensor]:
    return [
        torch.reshape(xi, shape)
        for xi, shape in zip(x.split(numel_list), shape_list)
    ]

def use_float64():
    torch.set_default_dtype(torch.float64)
