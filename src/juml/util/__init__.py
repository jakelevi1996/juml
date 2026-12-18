from juml.util.opt_util import (
    argmax_onehot,
    argmin_onehot,
    reg_lstsq,
)
from juml.util.acc_util import (
    multiclass_acc,
    binary_acc,
    batched_multiclass_acc,
)
from juml.util.entropy_util import (
    softmax_cross_entropy_from_logits,
    softmax_cross_entropy_from_probs,
    binary_cross_entropy_from_logits,
    binary_cross_entropy_from_probs,
    entropy_binary,
    entropy_categorical,
    kl_binary_from_logits,
    kl_categorical_from_logits,
)
from juml.util.math_util import (
    safe_divide,
    tensors_to_vector,
    tensors_to_vector_info,
    vector_to_tensors,
    use_float64,
)
from juml.util.print_util import (
    torch_set_print_options,
    TensorPrinter,
)
from juml.util.test_util import (
    error_if_not_finite,
    all_in_range,
    all_close_to_zero,
    all_close,
    set_torch_seed,
)
