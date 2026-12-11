import torch
import juml

def test_model_get_set_param_vector():
    juml.util.set_torch_seed("test_model_get_set_param_vector")

    model = juml.models.ReluMlp(2, 2, 10, 1)
    opt = torch.optim.Adam(model.parameters())
    dataset = juml.data.Xor()
    x, t = dataset.get_full_batch("train")
    x, t = dataset.format_batch(x, t)
    p1 = model.get_param_vector()

    assert juml.util.multiclass_acc(model.forward(x), t).item() <= 0.5

    for _ in range(200):
        y = model.forward(x)
        loss = juml.util.softmax_cross_entropy_from_logits(y, t, -1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert juml.util.multiclass_acc(model.forward(x), t).item() == 1.0

    p2 = model.get_param_vector()
    model.set_param_vector(p1)
    assert juml.util.multiclass_acc(model.forward(x), t).item() <= 0.5

    model.set_param_vector(p2)
    assert juml.util.multiclass_acc(model.forward(x), t).item() == 1.0
