# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Ascend support in the shared TorchAO linear and gated MLP rows."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OpsSelection, VeomniOp
from veomni.ops import torchao as ops
from veomni.ops.kernels.gated_mlp.standard import torchao as gated
from veomni.ops.kernels.linear.standard import torchao as linear
from veomni.utils import device
from veomni.utils.import_utils import is_package_available


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_ascend_runtime_checks_the_tensor_device_before_activation(monkeypatch):
    target = Mock(type="npu", index=1)
    runtime = Mock()
    runtime.get_device_name.side_effect = ["Ascend910B", "Ascend910_950"]
    plugin = Mock()
    monkeypatch.setattr(torch, "get_device_module", lambda device: runtime)
    monkeypatch.setattr(ops, "_CHECKED_ASCEND_DEVICES", set())
    monkeypatch.setattr(ops, "_require_torchao_version", lambda: None)
    monkeypatch.setitem(sys.modules, "torchao_ascend", plugin)
    operand = SimpleNamespace(device=target, ndim=2, shape=(32, 32))
    with pytest.raises(ValueError, match="emulated=False"):
        ops.torchao_fp8_linear(operand, operand, emulated=True)
    with pytest.raises(RuntimeError, match="Ascend 950"):
        ops.torchao_fp8_linear(operand, operand)
    plugin.activate.assert_not_called()
    ops._require_mxfp8_runtime(target)
    ops._require_ascend_runtime(target)
    runtime.get_device_name.assert_called_with(target)
    plugin.activate.assert_called_once_with()


@pytest.mark.parametrize("wrapper", [linear.wrapper, gated.wrapper])
@pytest.mark.parametrize("device_type,invalid", [("cuda", "hifp8"), ("npu", "nvfp4"), ("npu", "mxfp4")])
def test_projection_checks_tensor_device(wrapper, device_type, invalid):
    x = SimpleNamespace(device=SimpleNamespace(type=device_type))
    with pytest.raises(ValueError, match=f"dtype='{invalid}' on {device_type}"):
        wrapper(None, x, dtype=invalid)


@pytest.mark.parametrize("wrapper", [linear.wrapper, gated.wrapper])
def test_hifp8_rejects_other_devices_and_incompatible_options(wrapper):
    with pytest.raises(ValueError, match="on cpu"):
        wrapper(None, torch.empty(0), dtype="hifp8")
    x = SimpleNamespace(device=SimpleNamespace(type="npu"))
    for key, value in (("block_size", 32), ("recipe", "tensorwise"), ("emulated", True)):
        with pytest.raises(ValueError, match=key):
            wrapper(None, x, dtype="hifp8", **{key: value})


def _mlp(target):
    block = nn.Module()
    block.gate_proj = nn.Linear(32, 96)
    block.up_proj = nn.Linear(32, 96, bias=False)
    block.down_proj = nn.Linear(96, 32)
    return block.to(device=target, dtype=torch.bfloat16)


def _check_projections(block, x, project, run_linear, run_mlp):
    gate = project(x, block.gate_proj)
    up = project(x, block.up_proj)
    hidden = F.silu(gate.clamp(max=0.5)) * up.clamp(min=-0.5, max=0.5)
    expected = project(hidden, block.down_proj)
    with torch.no_grad():
        torch.testing.assert_close(run_linear(block.gate_proj, x), gate)
    out = run_mlp(block, x, swiglu_limit=0.5)
    torch.testing.assert_close(out, expected)
    leaves = (x, *block.parameters())
    for actual, reference in zip(
        torch.autograd.grad(out.sum(), leaves), torch.autograd.grad(expected.sum(), leaves), strict=True
    ):
        torch.testing.assert_close(actual, reference)


def test_hifp8_forward_backward_and_recipe(monkeypatch):
    calls = []

    def project(x, weight, bias, *, config):
        assert x.dtype == weight.dtype == torch.bfloat16
        calls.append(config)
        return F.linear(x, weight, bias)

    backend = SimpleNamespace(HiFloat8LinearConfig=SimpleNamespace, hifloat8_linear=project)
    monkeypatch.setitem(sys.modules, "torchao.hifloat8", backend)
    monkeypatch.setattr(ops, "_HIFP8_CONFIG", None)
    monkeypatch.setattr(ops, "_validate_torchao_device", lambda *args: None)
    monkeypatch.setattr(ops, "_require_ascend_runtime", lambda target: None)
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
    block = _mlp("cpu")
    _check_projections(
        block,
        x,
        lambda t, mod: mod(t),
        lambda mod, t: linear.wrapper(mod, t, dtype="hifp8"),
        lambda mod, t, **kw: gated.wrapper(mod, t, dtype="hifp8", **kw),
    )
    assert len(calls) == 4
    assert all(cfg is calls[0] for cfg in calls)
    assert vars(calls[0]) == {"input_dst_type_max": 15.0, "weight_dst_type_max": 15.0, "grad_dst_type_max": 224.0}
    empty = linear.wrapper(block.gate_proj, x[:, :0], dtype="hifp8")
    assert empty.shape == (2, 0, 96)
    assert len(calls) == 4
    with pytest.raises(TypeError, match="BF16"):
        linear.wrapper(block.gate_proj, x.float(), dtype="hifp8")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert linear.wrapper(block.gate_proj.float(), x.float(), dtype="hifp8").dtype == torch.bfloat16


@pytest.mark.parametrize("wrapper", [linear.wrapper, gated.wrapper])
def test_dual_axis_rejects_incompatible_options(wrapper):
    for target in ("cpu", "cuda"):
        x = SimpleNamespace(device=SimpleNamespace(type=target))
        with pytest.raises(ValueError, match="dual_axis"):
            wrapper(None, x, dtype="mxfp8", dual_axis=True)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"))
    for dtype in ("fp8", "hifp8", "mxfp4"):
        with pytest.raises(ValueError, match="dual_axis"):
            wrapper(None, x, dtype=dtype, dual_axis=True)
    for invalid in ("false", 1, None):
        with pytest.raises(ValueError, match="dual_axis must be a bool"):
            wrapper(None, x, dtype="mxfp8", dual_axis=invalid)


def test_dual_axis_dispatch_and_ragged_gradients(monkeypatch):
    pytest.importorskip("torchao")
    from torchao.prototype.moe_training.mxfp8_linear import mx_mm
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    calls = []

    def jit(rows, weight, *args):
        fp8 = torch.float8_e4m3fn
        assert args == (
            fp8,
            fp8,
            fp8,
            32,
            KernelPreference.AUTO,
            None,
            None,
            ScaleCalculationMode.RCEIL,
            False,
            None,
            "jit_quant",
        )
        assert rows.shape == (64, weight.shape[1])
        assert torch.count_nonzero(rows[34:]) == 0
        calls.append(weight.shape)
        return F.linear(rows, weight)

    def project(t, mod):
        # MXFP8 adds bias after the BF16 GEMM has already rounded its output.
        out = F.linear(t, mod.weight)
        return out if mod.bias is None else out + mod.bias

    monkeypatch.setattr(ops, "_validate_torchao_device", lambda *args: None)
    monkeypatch.setattr(ops, "_require_mxfp8_runtime", lambda target: None)
    monkeypatch.setattr(mx_mm, "apply", jit)
    block = _mlp("cpu")
    x = torch.randn(17, 2, 32, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    kwargs = {"dtype": "mxfp8", "dual_axis": True}
    _check_projections(
        block,
        x,
        project,
        lambda mod, t: linear.wrapper(mod, t, **kwargs),
        lambda mod, t, **kw: gated.wrapper(mod, t, **kwargs, **kw),
    )
    assert calls == [(96, 32), (96, 32), (96, 32), (32, 96)]
    empty = linear.wrapper(block.gate_proj, x[:, :0], **kwargs)
    assert empty.shape == (2, 0, 96)
    empty.sum().backward()
    assert not block.gate_proj.weight.grad.any()
    assert len(calls) == 4


def _require_ascend_950():
    if not device.IS_NPU_AVAILABLE or not is_package_available("torchao_ascend"):
        pytest.skip("Requires torchao-ascend on an NPU.")
    if not device.get_device_name().startswith(("Ascend950", "Ascend910_95")):
        pytest.skip("Requires Ascend 950.")


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_native_dual_axis_rceil_in_all_three_gemms():
    _require_ascend_950()
    # FLOOR clips 1.875 to 1.75 and would produce 196 instead of 225.
    x = torch.full((64, 64), 1.875, dtype=torch.bfloat16, device="npu", requires_grad=True)
    weight = x.detach().clone().requires_grad_()
    y = ops.torchao_mxfp8_linear(x, weight, dual_axis=True)
    dx, dw = torch.autograd.grad(y, (x, weight), x.detach())
    for result in (y, dx, dw):
        torch.testing.assert_close(result, torch.full_like(result, 225), rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize(
    "dtype,recipe,dual_axis",
    [
        ("fp8", "tensorwise", False),
        ("fp8", "rowwise", False),
        ("fp8", "rowwise_with_gw_hp", False),
        ("mxfp8", None, False),
        ("mxfp8", None, True),
        ("hifp8", None, False),
    ],
)
def test_native_ascend_projections(dtype, recipe, dual_axis):
    _require_ascend_950()
    import torchao_ascend

    torchao_ascend.activate()
    kwargs = {"dtype": dtype, "dual_axis": dual_axis}
    if dtype == "fp8":
        from torchao.float8.config import Float8LinearConfig
        from torchao.float8.float8_linear import Float8Linear

        kwargs["recipe"] = recipe
        config = replace(Float8LinearConfig.from_recipe_name(recipe), pad_inner_dim=True)

        def project(x, mod):
            return Float8Linear.from_float(mod, config)(x)
    elif dtype == "hifp8":
        from torchao.hifloat8 import HiFloat8LinearConfig, hifloat8_linear

        config = HiFloat8LinearConfig(input_dst_type_max=15.0, weight_dst_type_max=15.0, grad_dst_type_max=224.0)

        def project(x, mod):
            return hifloat8_linear(x, mod.weight, mod.bias, config=config)
    else:

        def project(x, mod):
            return ops.torchao_mxfp8_linear(x, mod.weight, mod.bias)

    selection = OpsSelection(name="torchao", kwargs=kwargs)
    _check_projections(
        _mlp("npu"),
        torch.randn(3, 32, dtype=torch.bfloat16, device="npu", requires_grad=True),
        project,
        VeomniOp("linear", "standard", selection),
        VeomniOp("gated_mlp", "standard", selection),
    )
