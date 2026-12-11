import torch
from jutility import util

def torch_set_print_options(
    precision:  int=3,
    threshold:  (int | float)=1e3,
    linewidth:  (int | float)=1e5,
    sci_mode:   bool=False,
):
    torch.set_printoptions(
        precision=precision,
        threshold=int(threshold),
        linewidth=int(linewidth),
        sci_mode=sci_mode,
    )

class TensorPrinter:
    def __init__(self, printer: (util.Printer | None)=None):
        if printer is None:
            printer = util.Printer()

        self.printer = printer

    @classmethod
    def format(self, x: torch.Tensor) -> str:
        parts = [
            "shape = %s" % list(x.shape),
            "numel = %s" % x.numel(),
            "dtype = %s" % x.dtype,
            str(x),
        ]
        return "\n".join(parts)

    def __call__(self, x: torch.Tensor, name: (str | None)=None):
        if name is not None:
            self.printer((" %s " % name).center(util.HLINE_LEN, "-"))
        else:
            self.printer.hline()

        self.printer(self.format(x))
        self.printer.hline()
