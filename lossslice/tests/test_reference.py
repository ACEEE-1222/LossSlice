"""FP32 sparse-vs-full parity and bounded writeback on CPU reference models."""

from copy import deepcopy

import pytest
import torch

from lossslice.models.adapter import execute, positions
from lossslice.models.deepseek_v41 import DeepSeekV41Reference
from lossslice.models.hysparse2 import HySparse2Reference


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(923)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize(
    "create",
    [
        lambda: HySparse2Reference(8, (0, 0, 0)),
        lambda: HySparse2Reference(8, (0, 1, 1)),
        lambda: DeepSeekV41Reference(8, 3, window=5),
        lambda: DeepSeekV41Reference(8, 3),
    ],
)
@pytest.mark.parametrize("mode", ["exact", "suffix"])
def test_fp32_forward_and_every_parameter_gradient(create, mode):
    full = create()
    sparse = deepcopy(full)
    inputs = torch.randn(208, 8, device="cpu")
    dense_inputs = inputs.clone().requires_grad_()
    sparse_inputs = inputs.clone().requires_grad_()
    offsets = (0, 47, 60, 208)
    targets = (7, 29, 46, 70, 169, 190, 205)
    dense_out = execute(full, dense_inputs, offsets, targets, mode="full")
    sparse_out = execute(sparse, sparse_inputs, offsets, targets, mode=mode)
    torch.testing.assert_close(dense_out, sparse_out, atol=3e-6, rtol=3e-6)
    objective = torch.randn_like(dense_out)
    (dense_out.tanh() * objective).sum().backward()
    (sparse_out.tanh() * objective).sum().backward()
    torch.testing.assert_close(dense_inputs.grad, sparse_inputs.grad, atol=4e-6, rtol=4e-6)
    sparse_grads = dict(sparse.named_parameters())
    for name, parameter in full.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(
            parameter.grad,
            sparse_grads[name].grad,
            atol=4e-6,
            rtol=4e-6,
            msg=lambda msg, name=name: f"{name}: {msg}",
        )


@pytest.mark.parametrize("budget", [0, 128])
def test_swa128_replay_matches_dense_computation_within_the_same_halo(budget):
    model = DeepSeekV41Reference(8, 3)
    inputs = torch.randn(300, 8)
    offsets = (0, 300)
    targets = (299,)
    state = model.produce(inputs, offsets)
    assert model.radii == (127, 127, 127)
    assert len(state.shared_kv) == 1
    admitted = positions(tuple(range(299 - budget, 300)), inputs)
    hidden = state.hidden.index_select(0, admitted)
    for layer in range(3):
        hidden = model.read(layer, hidden, admitted, admitted, state)
    replay = execute(
        model,
        inputs,
        offsets,
        targets,
        mode="replay",
        replay_radius=budget,
    )
    torch.testing.assert_close(replay, hidden[-1:], atol=3e-6, rtol=3e-6)
    exact = execute(model, inputs, offsets, targets)
    assert (exact - replay).abs().max().item() > 1e-6
    wide_replay = execute(
        model,
        inputs,
        offsets,
        targets,
        mode="replay",
        replay_radius=381,
    )
    torch.testing.assert_close(exact, wide_replay, atol=3e-6, rtol=3e-6)


def test_packed_segments_do_not_read_other_samples():
    model = DeepSeekV41Reference(8, 2)
    x = torch.randn(28, 8)
    modified = x.clone()
    modified[:18] += 10
    a = execute(model, x, (0, 18, 28), (19, 22))
    b = execute(model, modified, (0, 18, 28), (19, 22))
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
