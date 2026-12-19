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


"""Resolve VeOmni precision selections and run projections with torchao-ascend."""

from __future__ import annotations

from enum import Enum
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor


class _WeightOnly(Enum):
    """Weight-only QAT fake-quantization formats supported by torchao-ascend."""

    MXFP4 = "mxfp4"
    MXFP8 = "mxfp8"


# An omitted MX gradient uses the activation format. Weight-only QAT has no quantized gradient.
_PRECISIONS: dict[tuple[str, str, str | None], str | _WeightOnly] = {
    ("mxfp8", "mxfp8", "mxfp8"): "E4M3",
    ("mxfp8", "mxfp8", "mxfp8_e5m2"): "HYBRID",
    ("hifp8", "hifp8", "hifp8"): "HIF8",
    ("mxfp4", "mxfp8", "mxfp8"): "W4A8",
    ("mxfp4", "bf16", None): _WeightOnly.MXFP4,
    ("mxfp8", "bf16", None): _WeightOnly.MXFP8,
}


def linear_projection(
    weight_dtype: str | None = None,
    input_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    *,
    act_dtype: str | None = None,
):
    """Bind a dense projection using the validated input, weight and gradient formats."""
    weight, inputs, grad = _resolve_precision(weight_dtype, input_dtype, grad_dtype, block_size, act_dtype)
    return partial(_linear, input_dtype=inputs, weight_dtype=weight, grad_dtype=grad)


def grouped_projection(
    weight_dtype: str | None = None,
    input_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    *,
    act_dtype: str | None = None,
):
    """Bind a grouped projection taking [E,K,N] weights and cumulative expert ends."""
    operands = _resolve_precision(weight_dtype, input_dtype, grad_dtype, block_size, act_dtype)
    return partial(_group_gemm, precision=_PRECISIONS[operands])


def _load_backend():
    """Import ``torchao_ascend`` so its NPU patches and feature namespaces mount."""
    import torchao_ascend

    return torchao_ascend


def _load_mx_mm():
    """Load the NPU-patched ``mx_mm`` and its option enums after ``torchao_ascend``."""
    _load_backend()
    from torchao.prototype.moe_training.mxfp8_linear import mx_mm
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    return mx_mm, KernelPreference, ScaleCalculationMode


def _resolve_precision(
    weight_dtype: str | None,
    input_dtype: str | None,
    grad_dtype: str | None,
    block_size: int,
    act_dtype: str | None,
) -> tuple[str, str, str | None]:
    if input_dtype is None:
        input_dtype = act_dtype
    elif act_dtype is not None and act_dtype != input_dtype:
        raise ValueError("Conflicting input_dtype and legacy act_dtype for torchao_ascend.")
    if not weight_dtype or not input_dtype:
        raise ValueError("torchao_ascend requires both input_dtype and weight_dtype.")
    pair = (weight_dtype, input_dtype)
    if "hifp4" in pair or pair == ("mxfp4", "mxfp4"):
        raise NotImplementedError(f"torchao_ascend does not implement the operand pair {pair}.")
    if grad_dtype is None and input_dtype != "bf16":
        grad_dtype = input_dtype
    operands = (weight_dtype, input_dtype, grad_dtype)
    if operands not in _PRECISIONS:
        raise ValueError(f"Unsupported torchao_ascend precision: {input_dtype=}, {weight_dtype=}, {grad_dtype=}.")
    if input_dtype != "hifp8" and block_size != 32:
        raise ValueError("torchao_ascend requires block_size=32 for MX formats.")
    return operands


_CHECKED_ASCEND_DEVICES: set[torch.device] = set()


@torch._dynamo.assume_constant_result
def _check_device(device: torch.device) -> None:
    """Check the Ascend model once per device outside the compiled graph."""
    if device in _CHECKED_ASCEND_DEVICES:
        return
    if device.type != "npu":
        raise RuntimeError("torchao_ascend requires an Ascend 950 NPU.")
    name = torch.get_device_module(device).get_device_name(device)
    if "Ascend910_95" not in name and "Ascend950" not in name:
        raise RuntimeError(f"torchao_ascend requires an Ascend 950 NPU, found {name!r}.")
    _CHECKED_ASCEND_DEVICES.add(device)


def _bf16(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(t, DTensor):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    if t.device != device:
        raise ValueError("torchao_ascend operands must be on the same device.")
    if t.dtype == torch.bfloat16:
        return t
    if (
        t.dtype == torch.float32
        and torch.is_autocast_enabled("npu")
        and torch.get_autocast_dtype("npu") == torch.bfloat16
    ):
        return t.to(torch.bfloat16)
    raise ValueError(f"torchao_ascend expects BF16 operands or FP32 under BF16 NPU autocast, got {t.dtype}.")


def _check_projection(
    x: torch.Tensor, weight: torch.Tensor, grouped: bool, *, require_mx_alignment: bool = True
) -> None:
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    _check_device(x.device)
    rank = 3 if grouped else 2
    if weight.ndim != rank or x.ndim < 1 or (grouped and x.ndim != 2):
        raise ValueError(f"Invalid torchao_ascend projection shapes: {tuple(x.shape)}, {tuple(weight.shape)}.")
    k = weight.shape[-2] if grouped else weight.shape[-1]
    if x.shape[-1] != k or any(d == 0 for d in weight.shape[-2:]):
        raise ValueError("torchao_ascend requires matching input width and positive projection dimensions.")
    if require_mx_alignment and any(d % 32 for d in weight.shape[-2:]):
        raise ValueError("torchao_ascend MX projection dimensions must be divisible by 32.")


class _MXGroupedConfig(NamedTuple):
    """Read-only subset of the backend config consumed by mx_quant_group_gemm."""

    quant_format: str
    inputs: torch.dtype
    weight: torch.dtype | int
    grads: torch.dtype

    def get_key_dtype(self, key: str) -> torch.dtype | int:
        """Return the resolved input, weight or gradient dtype for the backend GMM."""
        return getattr(self, key)


_PROJECTION_CONFIGS: dict[tuple[str, bool], object] = {}


@torch._dynamo.assume_constant_result
def _projection_config(precision: str, *, grouped: bool):
    """Resolve fixed recipe metadata once, outside the compiled projection."""
    key = (precision, grouped)
    if key in _PROJECTION_CONFIGS:
        return _PROJECTION_CONFIGS[key]

    backend = _load_backend()
    if precision == "HIF8":
        hif8 = backend.hifloat8
        config_cls = hif8.HiFloat8GMMConfig if grouped else hif8.HiFloat8LinearConfig
        config = config_cls(input_dst_type_max=15.0, weight_dst_type_max=15.0, grad_dst_type_max=224.0)
    else:
        # Resolve the backend's FP8Format enums before tracing. Functional GMM
        # needs only these dtypes and the format, never mutable FSDP settings.
        mx = backend.mxfp8.MXFP8LinearConfig(quant_format=precision)
        config = _MXGroupedConfig(
            precision, mx.get_key_dtype("inputs"), mx.get_key_dtype("weight"), mx.get_key_dtype("grads")
        )
    _PROJECTION_CONFIGS[key] = config
    return config


def _load_mx_grouped_mm():
    """Load TorchAO's functional grouped MM after installing the NPU dispatchers."""
    _load_backend()
    from torchao.prototype.moe_training import _to_mxfp8_then_scaled_grouped_mm
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    return _to_mxfp8_then_scaled_grouped_mm, KernelPreference, ScaleCalculationMode


def _mxfp8_grouped_mm(x: torch.Tensor, weight: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Use the Ascend patch of TorchAO's grouped MM for all-E4M3 only."""
    grouped_mm, kernel_preference, scale_mode = _load_mx_grouped_mm()
    return grouped_mm(
        x,
        weight,
        offs=ends,
        out_dtype=torch.bfloat16,
        kernel_preference=kernel_preference.NPU,
        wgrad_with_hp=False,
        scale_calculation_mode=scale_mode.RCEIL,
        pad_token_groups_for_grouped_mm=False,
    )


def _w8_weight(weight: torch.Tensor) -> torch.Tensor:
    torchao_ascend = _load_backend()
    return torchao_ascend.mxfp8_qat.MXFP8FakeQuantization.apply(weight, 32)


def _mxfp4_roundtrip(weight: torch.Tensor) -> torch.Tensor:
    """Round only the weight to the MXFP4 grid using the Ascend MXTensor cast."""
    _load_backend()
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    from torchao.quantization.quantize_.common import KernelPreference

    quantized = MXTensor.to_mx(
        weight.contiguous(),
        elem_dtype=torch.float4_e2m1fn_x2,
        block_size=32,
        scaling_mode=ScaleCalculationMode.FLOOR,
        kernel_preference=KernelPreference.NPU,
    )
    # The NPU cast packs pairs of scales and pads K to a multiple of 64.
    return quantized.dequantize(weight.dtype)[..., : weight.shape[-1]]


def _fake_quant_weight(weight: torch.Tensor, weight_dtype: str) -> torch.Tensor:
    """Round [..., N, K] weights along K with a straight-through gradient."""
    if weight_dtype == "mxfp8":
        return _w8_weight(weight)
    with torch.no_grad():
        rounded = _mxfp4_roundtrip(weight.reshape(-1, weight.shape[-1])).reshape_as(weight)
    if torch.is_grad_enabled() and weight.requires_grad:
        return rounded + (weight - weight.detach())
    return rounded


def _hifloat8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Use independent per-tensor ranges for the input, weight and output gradient."""
    config = _projection_config("HIF8", grouped=False)
    return _load_backend().hifloat8.hifloat8_linear(x, weight, bias, config=config)


def _mx_quant_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    grad_dtype: torch.dtype,
) -> torch.Tensor:
    """Adapt the patched TorchAO mx_mm calling convention for on-the-fly quantization."""
    mx_mm, kernel_preference, scale_mode = _load_mx_mm()
    # Match GPU scaling for all-E4M3. Hybrid and W4A8 keep FLOOR.
    all_e4m3 = input_dtype == weight_dtype == grad_dtype == torch.float8_e4m3fn
    return mx_mm.apply(
        x,
        weight,
        input_dtype,
        weight_dtype,
        grad_dtype,
        32,
        kernel_preference.AUTO,
        None,
        None,
        scale_mode.RCEIL if all_e4m3 else scale_mode.FLOOR,
        False,
        None,
        "jit_quant",
    )


def _linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    input_dtype: str,
    weight_dtype: str,
    grad_dtype: str | None,
) -> torch.Tensor:
    """Apply a validated projection with a local [N,K] weight."""
    _check_projection(x, weight, grouped=False, require_mx_alignment=input_dtype != "hifp8")
    x, weight = _bf16(x, x.device), _bf16(weight, x.device)
    if bias is not None:
        bias = _bf16(bias, x.device)
        if bias.shape != (weight.shape[0],):
            raise ValueError("torchao_ascend linear bias must match the output width.")
    if x.numel() == 0:
        return F.linear(x, weight, bias)
    if input_dtype == "hifp8":
        return _hifloat8_linear(x, weight, bias)
    if input_dtype == "bf16":
        return F.linear(x, _fake_quant_weight(weight, weight_dtype), bias)
    output = _mx_quant_linear(
        x,
        weight,
        input_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float4_e2m1fn_x2 if weight_dtype == "mxfp4" else torch.float8_e4m3fn,
        grad_dtype=torch.float8_e5m2 if grad_dtype == "mxfp8_e5m2" else torch.float8_e4m3fn,
    )
    return output if bias is None else output + bias


def _group_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    *,
    precision: str | _WeightOnly,
) -> torch.Tensor:
    """Project grouped rows with [E,K,N] weights and cumulative int64 expert ends."""
    _check_projection(x, weight, grouped=True)
    if (
        isinstance(group_list, DTensor)
        or group_list.shape != (weight.shape[0],)
        or group_list.dtype != torch.int64
        or group_list.device != x.device
    ):
        raise ValueError(
            "torchao_ascend group_list must be a local int64 cumulative count per expert on the input device."
        )
    x, weight = _bf16(x, x.device), _bf16(weight, x.device)
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[-1])) + x.sum() + weight[:0].sum()
    if precision == "E4M3":
        return _mxfp8_grouped_mm(x, weight, group_list)

    torchao_ascend = _load_backend()
    if isinstance(precision, _WeightOnly):
        # The projection passes a transposed view of [E, N, K]. Restore the
        # original storage before quantizing, without copying an [E, K, N] weight.
        counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
        quantized_weight = _fake_quant_weight(weight.transpose(1, 2).contiguous(), precision.value)
        # w8a16_grouped_matmul is the backend's exported alias for BF16 grouped
        # matmul. Both recipes already performed the weight-only cast above.
        return torchao_ascend.mxfp8_qat.w8a16_grouped_matmul(x, quantized_weight.contiguous(), counts)

    config = _projection_config(precision, grouped=True)
    if precision == "HIF8":
        return torchao_ascend.hifloat8.hifloat8_gmm(x, weight, group_list, config=config)

    return torchao_ascend.mxfp8.mx_quant_group_gemm(
        x,
        weight.contiguous(),
        group_list,
        config,
        # Upstream's forward-only branch skips the FP4 weight conversion on W4A8.
        grad_enabled=torch.is_grad_enabled() or precision == "W4A8",
        group_list_type=0,
    )
