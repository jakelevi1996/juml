import torch
import torch.utils.data
from juml.models.ff import FeedForwardModel
from juml.data.classification import ClassificationDataset
from juml.device import DeviceConfig

def multiclass_acc(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    y_hard = y.argmax(-1)
    t_hard = t.argmax(-1)
    acc = torch.where(t_hard == y_hard, 1.0, 0.0).mean()
    return acc

def binary_acc(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    y_hard = torch.where(y > 0.5, 1, 0)
    acc = torch.where(t == y_hard, 1.0, 0.0).mean()
    return acc

def batched_multiclass_acc(
    model:          FeedForwardModel,
    data_loader:    torch.utils.data.DataLoader,
    dataset:        ClassificationDataset,
    device_cfg:     DeviceConfig,
) -> float:
    n_correct = 0
    n_total   = 0
    for x, t in data_loader:
        x, t = device_cfg.set_tensor_device(x, t)
        x, t = dataset.format_batch(x, t)
        y = model.forward(x)
        acc_bool = y.argmax(-1) == t.argmax(-1)
        n_correct += torch.where(acc_bool, 1, 0).sum().item()
        n_total   += acc_bool.numel()

    return n_correct / n_total
