import torch

from src.models import EvolveSAGE, RACSAGEv2, build_model, count_parameters


def test_evolve_shape_and_time_none():
    torch.manual_seed(0)
    x = torch.randn(12, 7)
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    time = torch.randint(1, 6, (12,))
    model = EvolveSAGE(7, hidden=8, num_steps=5, time_rank=2)
    logits, aux = model(x, edge, time=time)
    assert logits.shape == (12, 1)
    assert aux is None
    logits2, _ = model(x, edge, time=None)
    assert logits2.shape == (12, 1)


def test_evolve_parameter_efficiency():
    full = build_model("temporalsage", 16, hidden=16, num_steps=49)
    low = build_model("evolvesage", 16, hidden=16, num_steps=49, time_rank=2)
    assert count_parameters(low) < count_parameters(full) / 3


def test_racsagev2_separates_self_and_neighbour():
    torch.manual_seed(1)
    x = torch.randn(10, 6)
    edge = torch.tensor([[0, 1, 2], [1, 2, 3]])
    agg = torch.randn(10, 4)
    m = RACSAGEv2(6, hidden=5, agg_dim=4)
    logits, aux = m(x, edge, agg)
    assert logits.shape == (10, 1)
    assert "gate_mean" in aux and "gated_msg" in aux
    assert aux["gated_msg"].shape == (10, 5)


def test_evolve_smoothness_nonnegative():
    model = EvolveSAGE(5, hidden=6, num_steps=4, time_rank=2)
    loss = model.temporal_smoothness()
    assert loss.ndim == 0 and float(loss) >= 0
