# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Contract and accelerator checks for VeOmni's torchao_ascend quantized projections."""

from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import resolve_op, torchao_ascend
from veomni.ops.kernels.linear.standard import torchao_ascend as linear_ascend
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_package_available


_cpu = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@_cpu
@pytest.mark.parametrize(
    ("weight", "act", "grad", "block", "error"),
    [
        (None, "bf16", None, 32, ValueError),
        ("mxfp8", None, None, 32, ValueError),
        ("hifp4", "hifp8", None, 32, NotImplementedError),
        ("mxfp4", "mxfp4", None, 32, NotImplementedError),
        ("hifp8", "bf16", None, 32, ValueError),
        ("mxfp8", "bf16", "mxfp8", 32, ValueError),
        ("mxfp4", "bf16", "bf16", 32, ValueError),
        ("mxfp8", "mxfp8", "", 32, ValueError),
        ("hifp8", "hifp8", "mxfp8_e5m2", 32, ValueError),
        ("mxfp4", "mxfp8", "mxfp8_e5m2", 32, ValueError),
        ("mxfp8", "mxfp8", None, 16, ValueError),
    ],
)
def test_invalid_recipe_before_device_dispatch(weight, act, grad, block, error):
    with pytest.raises(error):
        torchao_ascend.linear_projection(weight, act, grad, block)


@_cpu
@pytest.mark.parametrize("projection", [torchao_ascend.linear_projection, torchao_ascend.grouped_projection])
def test_input_dtype_alias_and_conflicts(projection):
    for options in ({"input_dtype": "bf16"}, {"act_dtype": "bf16"}, {"input_dtype": "bf16", "act_dtype": "bf16"}):
        assert callable(projection(weight_dtype="mxfp4", **options))
    with pytest.raises(ValueError, match="Conflicting"):
        projection(weight_dtype="mxfp8", input_dtype="mxfp8", act_dtype="bf16")


@_cpu
@pytest.mark.parametrize(
    ("weight", "grad", "expected_weight", "expected_grad", "scale"),
    [
        ("mxfp8", None, torch.float8_e4m3fn, torch.float8_e4m3fn, "RCEIL"),
        ("mxfp8", "mxfp8", torch.float8_e4m3fn, torch.float8_e4m3fn, "RCEIL"),
        ("mxfp8", "mxfp8_e5m2", torch.float8_e4m3fn, torch.float8_e5m2, "FLOOR"),
        ("mxfp4", None, torch.float4_e2m1fn_x2, torch.float8_e4m3fn, "FLOOR"),
    ],
)
def test_dense_mx_operands(monkeypatch, weight, grad, expected_weight, expected_grad, scale):
    def apply(x, w, xd, wd, gd, block, kernel, dim0, dim1, rounding, hp, owner, mode):
        assert (xd, wd, gd) == (torch.float8_e4m3fn, expected_weight, expected_grad)
        assert (block, kernel, dim0, dim1, rounding, hp, owner, mode) == (
            32,
            "auto",
            None,
            None,
            scale,
            False,
            None,
            "jit_quant",
        )
        return F.linear(x, w)

    def load():
        return (
            SimpleNamespace(apply=apply),
            SimpleNamespace(AUTO="auto"),
            SimpleNamespace(RCEIL="RCEIL", FLOOR="FLOOR"),
        )

    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_load_mx_mm", load)
    layer = torch.nn.Linear(32, 64, dtype=torch.bfloat16)
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    actual = linear_ascend.wrapper(layer, x, input_dtype="mxfp8", weight_dtype=weight, grad_dtype=grad)
    torch.testing.assert_close(actual, F.linear(x, layer.weight) + layer.bias)


@_cpu
def test_hifp8_per_tensor_linear(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)

    def project(x, weight, bias, *, config):
        assert (config.input_dst_type_max, config.weight_dst_type_max, config.grad_dst_type_max) == (15.0, 15.0, 224.0)
        return F.linear(x, weight, bias)

    hif8 = SimpleNamespace(HiFloat8LinearConfig=SimpleNamespace, hifloat8_linear=project)
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: SimpleNamespace(hifloat8=hif8))
    monkeypatch.setattr(torchao_ascend, "_PROJECTION_CONFIGS", {})
    layer = torch.nn.Linear(64, 16, dtype=torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    for grad_dtype in (None, "hifp8"):
        y = linear_ascend.wrapper(
            layer, x, weight_dtype="hifp8", input_dtype="hifp8", grad_dtype=grad_dtype, block_size=16
        )
        torch.testing.assert_close(y, layer(x))


@_cpu
@pytest.mark.parametrize("reentrant", [None, False, True])
def test_w4a16_eval_and_checkpoint_keep_ste(monkeypatch, reentrant):
    # Substitute only the hardware cast. The real projection must keep X unrounded,
    # use the rounded weight for dX, and propagate the full dW to the master.
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_mxfp4_roundtrip", lambda w: (w * 8).round() / 8)
    layer = torch.nn.Linear(32, 64, dtype=torch.bfloat16)
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)

    def project(tokens):
        return linear_ascend.wrapper(layer, tokens, act_dtype="bf16", weight_dtype="mxfp4")

    with torch.no_grad():
        rounded = (layer.weight * 8).round() / 8
        expected = F.linear(x, rounded, layer.bias)
        torch.testing.assert_close(project(x), expected)
    y = project(x) if reentrant is None else checkpoint(project, x, use_reentrant=reentrant)
    torch.testing.assert_close(y, expected)
    dy = torch.randn_like(y)
    y.backward(dy)
    torch.testing.assert_close(x.grad, dy @ rounded)
    torch.testing.assert_close(layer.weight.grad, dy.flatten(0, 1).t() @ x.detach().flatten(0, 1))
    torch.testing.assert_close(layer.bias.grad, dy.flatten(0, 1).sum(0))


@_cpu
def test_w8a16_grouped_calls_backend_with_out_first_weights_and_counts(monkeypatch):
    x = torch.randn(5, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 32, 64, dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([2, 2, 5])

    def fake_quant(weight, block_size):
        assert block_size == 32
        torch.testing.assert_close(weight, w.transpose(1, 2))
        return weight

    def grouped_mm(tokens, weights, counts):
        torch.testing.assert_close(counts, torch.tensor([2, 0, 3]))
        return torch.cat(
            [F.linear(chunk, expert) for chunk, expert in zip(tokens.split(counts.tolist()), weights, strict=True)]
        )

    qat = SimpleNamespace(MXFP8FakeQuantization=SimpleNamespace(apply=fake_quant), w8a16_grouped_matmul=grouped_mm)
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: SimpleNamespace(mxfp8_qat=qat))
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    result = torchao_ascend.grouped_projection("mxfp8", "bf16", None, 32)(x, w, ends)
    torch.testing.assert_close(result, torch.cat((x[:2] @ w[0], x[2:] @ w[2])))
    result.sum().backward()
    torch.testing.assert_close(w.grad[1], torch.zeros_like(w[1]))


@_cpu
def test_ascend_device_check_caches_only_successful_devices(monkeypatch):
    class Device(NamedTuple):
        type: str
        index: int

    names = ["Ascend950", "Ascend910B"]
    queries = []

    def get_device_name(device):
        queries.append(device.index)
        return names[device.index]

    monkeypatch.setattr(torchao_ascend, "_CHECKED_ASCEND_DEVICES", set())
    monkeypatch.setattr(torch, "get_device_module", lambda _: SimpleNamespace(get_device_name=get_device_name))
    torchao_ascend._check_device(Device("npu", 0))
    torchao_ascend._check_device(Device("npu", 0))
    with pytest.raises(RuntimeError, match="Ascend910B"):
        torchao_ascend._check_device(Device("npu", 1))
    names[1] = "Ascend910_95"
    torchao_ascend._check_device(Device("npu", 1))
    torchao_ascend._check_device(Device("npu", 1))
    assert queries == [0, 1, 1]


@_cpu
def test_cpu_is_rejected_even_for_empty_input():
    with pytest.raises(RuntimeError, match="Ascend 950"):
        torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)(torch.empty(0, 32), torch.empty(32, 32))


@_cpu
@pytest.mark.parametrize("grad_dtype", [None, "mxfp8"])
@pytest.mark.parametrize("training", [False, True])
def test_grouped_e4m3_uses_rceil_and_keeps_offsets(monkeypatch, grad_dtype, training):
    x = torch.randn(5, 32, dtype=torch.bfloat16, requires_grad=True)
    base = torch.randn(3, 64, 32, dtype=x.dtype, requires_grad=True)
    weight = base.transpose(1, 2)
    ends = torch.tensor([2, 2, 5])

    def mm(
        tokens,
        w,
        *,
        offs,
        out_dtype,
        kernel_preference,
        wgrad_with_hp,
        scale_calculation_mode,
        pad_token_groups_for_grouped_mm,
    ):
        assert tokens is x and w is weight and offs is ends
        assert out_dtype == torch.bfloat16 and kernel_preference == "npu"
        assert scale_calculation_mode == "rceil" and not wgrad_with_hp and not pad_token_groups_for_grouped_mm
        return torch.cat((tokens[:2] @ w[0], tokens[2:] @ w[2]))

    def load():
        return mm, SimpleNamespace(NPU="npu"), SimpleNamespace(RCEIL="rceil")

    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_load_mx_grouped_mm", load)
    with torch.set_grad_enabled(training):
        result = torchao_ascend.grouped_projection("mxfp8", "mxfp8", grad_dtype)(x, weight, ends)
    assert result.requires_grad == training
    if training:
        result.sum().backward()
        torch.testing.assert_close(base.grad[1], torch.zeros_like(base[1]))


@_cpu
def test_grouped_hifloat8_ranges(monkeypatch):
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    w = torch.randn(2, 64, 32, dtype=x.dtype).transpose(1, 2)
    ends = torch.tensor([0, 3])

    def mm(tokens, weight, offsets, *, config):
        assert tokens is x and weight is w and offsets is ends
        assert (config.input_dst_type_max, config.weight_dst_type_max, config.grad_dst_type_max) == (15.0, 15.0, 224.0)
        return tokens @ weight[1]

    hif8 = SimpleNamespace(HiFloat8GMMConfig=SimpleNamespace, hifloat8_gmm=mm)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: SimpleNamespace(hifloat8=hif8))
    monkeypatch.setattr(torchao_ascend, "_PROJECTION_CONFIGS", {})
    result = torchao_ascend.grouped_projection("hifp8", "hifp8")(x, w, ends)
    torch.testing.assert_close(result, x @ w[1])


@_cpu
@pytest.mark.parametrize("reentrant", [None, False, True])
def test_grouped_w4a16_quantizes_k_and_keeps_ste(monkeypatch, reentrant):
    x = torch.randn(5, 96, dtype=torch.bfloat16, requires_grad=True)
    base = torch.randn(3, 64, 96, dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([2, 2, 5])

    def cast(rows):
        assert rows.shape == (3 * 64, 96) and not torch.is_grad_enabled()
        torch.testing.assert_close(rows, base.flatten(0, 1))
        return (rows * 8).round() / 8

    def mm(tokens, weights, counts):
        torch.testing.assert_close(counts, torch.tensor([2, 0, 3]))
        return torch.cat((F.linear(tokens[:2], weights[0]), F.linear(tokens[2:], weights[2])))

    qat = SimpleNamespace(w8a16_grouped_matmul=mm)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: SimpleNamespace(mxfp8_qat=qat))
    monkeypatch.setattr(torchao_ascend, "_mxfp4_roundtrip", cast)
    project = torchao_ascend.grouped_projection("mxfp4", "bf16")

    def run(tokens, w):
        return project(tokens, w.transpose(1, 2), ends)

    with torch.no_grad():
        rounded = (base * 8).round() / 8
        ref = torch.cat((x[:2] @ rounded[0].T, x[2:] @ rounded[2].T))
        torch.testing.assert_close(run(x, base), ref)
    y = run(x, base) if reentrant is None else checkpoint(run, x, base, use_reentrant=reentrant)
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(y)
    y.backward(dy)
    torch.testing.assert_close(x.grad, torch.cat((dy[:2] @ rounded[0], dy[2:] @ rounded[2])))
    torch.testing.assert_close(base.grad[0], dy[:2].T @ x[:2])
    torch.testing.assert_close(base.grad[1], torch.zeros_like(base[1]))
    torch.testing.assert_close(base.grad[2], dy[2:].T @ x[2:])


@_cpu
@pytest.mark.parametrize(
    ("weight_dtype", "grad_dtype", "recipe", "needs_dual_axis"),
    [("mxfp4", None, "W4A8", True), ("mxfp8", "mxfp8_e5m2", "HYBRID", False)],
)
def test_mx_grouped_forward_only_dispatch(monkeypatch, weight_dtype, grad_dtype, recipe, needs_dual_axis):
    x = torch.empty(3, 32, dtype=torch.bfloat16)
    w = x.new_empty(2, 64, 32).transpose(1, 2)
    ends = torch.tensor([0, 3])
    result = x.new_empty(3, 64)
    dtypes = {
        "inputs": torch.float8_e4m3fn,
        "weight": torch.float4_e2m1fn_x2 if recipe == "W4A8" else torch.float8_e4m3fn,
        "grads": torch.float8_e5m2 if recipe == "HYBRID" else torch.float8_e4m3fn,
    }

    def mx_grouped(tokens, weights, group_list, config, *, grad_enabled, group_list_type):
        assert tokens is x and group_list is ends
        assert weights.is_contiguous() and weights.shape == w.shape
        assert config.quant_format == recipe
        assert {key: config.get_key_dtype(key) for key in dtypes} == dtypes
        assert grad_enabled is needs_dual_axis and group_list_type == 0
        return result

    def make_config(*, quant_format):
        assert quant_format == recipe
        return SimpleNamespace(get_key_dtype=dtypes.__getitem__)

    backend = SimpleNamespace(mxfp8=SimpleNamespace(mx_quant_group_gemm=mx_grouped, MXFP8LinearConfig=make_config))
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: backend)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_PROJECTION_CONFIGS", {})
    with torch.no_grad():
        assert torchao_ascend.grouped_projection(weight_dtype, "mxfp8", grad_dtype)(x, w, ends) is result


@_cpu
def test_projection_configs_are_isolated_and_compile_as_constants(monkeypatch):
    builds = []

    def mx_config(*, quant_format):
        builds.append(quant_format)
        dtypes = dict.fromkeys(("inputs", "weight", "grads"), torch.float8_e4m3fn)
        if quant_format == "HYBRID":
            dtypes["grads"] = torch.float8_e5m2
        else:
            dtypes["weight"] = 35  # Stand-in for the vendor FP4 dtype code.
        return SimpleNamespace(get_key_dtype=dtypes.__getitem__)

    def hi_config(kind, **ranges):
        builds.append(kind)
        return SimpleNamespace(kind=kind, **ranges)

    backend = SimpleNamespace(
        mxfp8=SimpleNamespace(MXFP8LinearConfig=mx_config),
        hifloat8=SimpleNamespace(
            HiFloat8LinearConfig=lambda **kw: hi_config("linear", **kw),
            HiFloat8GMMConfig=lambda **kw: hi_config("grouped", **kw),
        ),
    )
    monkeypatch.setattr(torchao_ascend, "_load_backend", lambda: backend)
    monkeypatch.setattr(torchao_ascend, "_PROJECTION_CONFIGS", {})

    def forward(x):
        hybrid = torchao_ascend._projection_config("HYBRID", grouped=True)
        w4a8 = torchao_ascend._projection_config("W4A8", grouped=True)
        dense = torchao_ascend._projection_config("HIF8", grouped=False)
        grouped = torchao_ascend._projection_config("HIF8", grouped=True)
        assert hybrid.get_key_dtype("grads") == torch.float8_e5m2
        assert w4a8.get_key_dtype("weight") == 35
        assert dense.kind == "linear" and grouped.kind == "grouped"
        return x * dense.input_dst_type_max + grouped.grad_dst_type_max

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    for fn in (compiled, forward, compiled):
        x = torch.randn(2)
        torch.testing.assert_close(fn(x), x * 15.0 + 224.0)
    assert sorted(builds) == ["HYBRID", "W4A8", "grouped", "linear"]


@_cpu
def test_invalid_projection_shapes_and_group_metadata(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    linear = torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)
    grouped = torchao_ascend.grouped_projection("mxfp8", "mxfp8", None, 32)
    x = torch.empty(0, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 32"):
        linear(x, x.new_empty(33, 32))
    with pytest.raises(ValueError, match="bias"):
        linear(x, x.new_empty(64, 32), x.new_empty(32))
    for ends in (torch.zeros(2, dtype=torch.int32), torch.zeros(3, dtype=torch.int64)):
        with pytest.raises(ValueError, match="int64 cumulative count per expert"):
            grouped(x, x.new_empty(2, 32, 64), ends)


@_cpu
def test_empty_projections_keep_both_weight_gradients(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    linear = torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)
    grouped = torchao_ascend.grouped_projection("mxfp8", "mxfp8", None, 32)
    x = torch.empty(0, 32, dtype=torch.bfloat16, requires_grad=True)
    dense = torch.randn(64, 32, dtype=x.dtype, requires_grad=True)
    experts = torch.randn(3, 64, 32, dtype=x.dtype, requires_grad=True)
    y = linear(x, dense)
    z = grouped(y, experts, torch.zeros(3, dtype=torch.int64))
    z.sum().backward()
    assert z.shape == x.shape and x.grad is not None
    for weight in (dense, experts):
        torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


@pytest.fixture
def ascend_950():
    pytest.importorskip("torch_npu")
    if not all(is_package_available(pkg) for pkg in ("torchao_ascend", "torchao")):
        pytest.skip("Requires torchao and torchao-ascend")
    device = torch.get_device_module("npu")
    if not device.is_available() or not any(s in device.get_device_name() for s in ("Ascend950", "Ascend910_95")):
        pytest.skip("Requires an Ascend 950 NPU")


@pytest.mark.parametrize(
    ("weight_dtype", "input_dtype", "grad_dtype"),
    [
        ("mxfp8", "mxfp8", None),
        ("hifp8", "hifp8", None),
        ("mxfp4", "bf16", None),
        ("mxfp4", "mxfp8", None),
        ("mxfp8", "bf16", None),
        ("mxfp8", "mxfp8", "mxfp8_e5m2"),
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_ascend_projection_and_gradients(ascend_950, weight_dtype, input_dtype, grad_dtype, grouped):
    torch.manual_seed(17)
    recipe = (weight_dtype, input_dtype, grad_dtype, 32)
    x = torch.randn(64, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    shape = (3, 64, 128) if grouped else (128, 64)
    w = torch.randn(shape, device=x.device, dtype=x.dtype, requires_grad=True)
    if grouped:
        ends = torch.tensor([32, 32, 64], device=x.device, dtype=torch.int64)
        expected = torch.cat([x[:32] @ w[0], x[32:] @ w[2]])
        actual = torchao_ascend.grouped_projection(*recipe)(x, w, ends)
        params = (x, w)
    else:
        bias = torch.randn(128, device=x.device, dtype=x.dtype, requires_grad=True)
        expected = F.linear(x.reshape(2, 32, 64), w, bias)
        actual = torchao_ascend.linear_projection(*recipe)(x.reshape(2, 32, 64), w, bias)
        params = (x, w, bias)
    dy = torch.randn_like(expected)
    gradients = torch.autograd.grad(actual, params, dy)
    references = torch.autograd.grad(expected, params, dy)
    tolerance = 0.20 if weight_dtype == "mxfp4" else 0.16 if weight_dtype == "hifp8" else 0.12
    if weight_dtype == "hifp8":
        tolerance = 0.09  # Distinguish the training ranges from native per-tensor scaling.
    for result, reference in zip((actual, *gradients), (expected, *references)):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        relative_error = (result.float() - reference.float()).norm() / reference.float().norm()
        assert relative_error.item() < tolerance


@pytest.mark.parametrize(("grad_dtype", "expected"), [(None, 225.0), ("mxfp8_e5m2", 196.0)], ids=["e4m3", "hybrid"])
def test_dense_mxfp8_block_scaling(ascend_950, grad_dtype, expected):
    # A block of 1.875 clips to 1.75 with FLOOR. RCEIL preserves it exactly.
    layer = torch.nn.Linear(64, 64, device="npu", dtype=torch.bfloat16, bias=False)
    torch.nn.init.constant_(layer.weight, 1.875)
    x = torch.full_like(layer.weight, 1.875, requires_grad=True)
    y = linear_ascend.wrapper(layer, x, input_dtype="mxfp8", weight_dtype="mxfp8", grad_dtype=grad_dtype)
    y.backward(torch.full_like(y, 1.875))
    for tensor in (y, x.grad, layer.weight.grad):
        torch.testing.assert_close(tensor, torch.full_like(x, expected), atol=0, rtol=0)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires an Ascend NPU")
@pytest.mark.parametrize(("value", "expected"), [(480.0, 230400.0), (300.0, 82944.0)])
def test_grouped_mxfp8_block_scaling(ascend_950, value, expected):
    # 480 distinguishes RCEIL from FLOOR. 300 detects an accidental BF16 dW.
    x = torch.zeros(64, 64, device="npu", dtype=torch.bfloat16)
    w = x.new_zeros(3, 128, 64)
    dy = x.new_zeros(64, 128)
    x[0, 0] = w[0, 0, 0] = dy[0, 0] = value
    ends = torch.tensor([17, 17, 64], device=x.device, dtype=torch.int64)
    project = torchao_ascend.grouped_projection("mxfp8", "mxfp8")
    with torch.no_grad():
        eval_output = project(x, w.transpose(1, 2), ends)
    y = project(x.requires_grad_(), w.requires_grad_().transpose(1, 2), ends)
    y.backward(dy)
    for tensor in (eval_output, y, x.grad, w.grad):
        ref = torch.zeros_like(tensor)
        ref[(0,) * ref.ndim] = expected
        torch.testing.assert_close(tensor, ref, atol=0, rtol=0)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires an Ascend NPU")
def test_grouped_w4a16_checkpoint_matches_individual_linears(ascend_950):
    x = torch.randn(64, 96, device="npu", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 64, 96, device=x.device, dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([17, 17, 64], device=x.device, dtype=torch.int64)
    project = torchao_ascend.grouped_projection("mxfp4", "bf16")
    dense = torchao_ascend.linear_projection("mxfp4", "bf16")

    def run(tokens, weight):
        return project(tokens, weight.transpose(1, 2), ends)

    with torch.no_grad():
        eval_output = run(x, w)
    y = checkpoint(run, x, w, use_reentrant=True)
    ref = torch.cat([dense(x[:17], w[0]), dense(x[17:], w[2])])
    torch.testing.assert_close(y, eval_output, atol=0, rtol=0)
    torch.testing.assert_close(y, ref)
    dy = torch.randn_like(y)
    y.backward(dy)
    torch.testing.assert_close((x.grad, w.grad), torch.autograd.grad(ref, (x, w), dy))


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires an Ascend NPU")
@pytest.mark.parametrize("variant", ["standard", "geglu"])
@pytest.mark.parametrize("grad_dtype", [None, "mxfp8_e5m2"], ids=["e4m3", "hybrid"])
def test_ascend_gated_mlp_matches_three_linear_calls(ascend_950, variant, grad_dtype):
    mlp = torch.nn.Module()
    mlp.gate_proj = torch.nn.Linear(64, 128, bias=False)
    mlp.up_proj = torch.nn.Linear(64, 128)
    mlp.down_proj = torch.nn.Linear(128, 64)
    mlp.to(device="npu", dtype=torch.bfloat16)
    x = torch.randn(2, 32, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    recipe = {"input_dtype": "mxfp8", "weight_dtype": "mxfp8", "grad_dtype": grad_dtype}
    row = resolve_op("gated_mlp", variant, "torchao_ascend").wrapper
    options = {"swiglu_limit": 0.3, "clamp_dtype": "fp32"} if variant == "standard" else {}
    actual = row(mlp, x, **recipe, **options)
    gate = linear_ascend.wrapper(mlp.gate_proj, x, **recipe)
    up = linear_ascend.wrapper(mlp.up_proj, x, **recipe)
    if variant == "standard":
        hidden = F.silu(gate.float().clamp(max=0.3)) * up.float().clamp(-0.3, 0.3)
    else:
        hidden = F.gelu(gate, approximate="tanh") * up
    expected = linear_ascend.wrapper(mlp.down_proj, hidden.to(x.dtype), **recipe)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(actual)
    params = (x, *mlp.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params, dy), torch.autograd.grad(expected, params, dy))


def test_w4a16_native_eval_and_reentrant_checkpoint(ascend_950):
    # 96 features require the NPU cast to pad one 32-element block.
    layer = torch.nn.Linear(96, 64, device="npu", dtype=torch.bfloat16)
    x = torch.randn(3, 2, 96, device="npu", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()

    def project(tokens):
        return linear_ascend.wrapper(layer, tokens, input_dtype="bf16", weight_dtype="mxfp4")

    with torch.no_grad():
        y_eval = project(x)
    y = checkpoint(project, x, use_reentrant=True)
    torch.testing.assert_close(y, y_eval, atol=0, rtol=0)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(layer.weight.grad, dy.reshape(-1, 64).t() @ x.detach().reshape(-1, 96))
