import torch
from jutility import cli
from juml.util.math_util import (
    tensors_to_vector,
    tensors_to_vector_info,
    vector_to_tensors,
)

class Model(torch.nn.Module):
    def _torch_module_init(self):
        super().__init__()

    def get_param_vector(self) -> torch.Tensor:
        return tensors_to_vector(*self.parameters())

    def set_param_vector(self, x: torch.Tensor):
        shape_list, numel_list = tensors_to_vector_info(*self.parameters())
        v_list = vector_to_tensors(x, shape_list, numel_list)
        with torch.no_grad():
            for p, v in zip(self.parameters(), v_list):
                p.copy_(v)

    def get_num_params(self) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
        )

    @classmethod
    def get_cli_options(cls) -> list[cli.Arg]:
        raise NotImplementedError()

    @classmethod
    def get_cli_arg(cls, **kwargs):
        return cli.ObjectArg(
            cls,
            *cls.get_cli_options(),
            tag=cls.get_tag(),
            **kwargs,
        )

    @classmethod
    def get_tag(cls) -> (str | None):
        return None

    def __repr__(self) -> str:
        return type(self).__name__
