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

"""Block-diagonal Ascend projections with one uniform token group per head group."""

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from ....torchao_ascend import _bf16, grouped_projection
from .._module import resolve_projection


def wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    input_dtype: str | None = None,
    weight_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    act_dtype: str | None = None,
) -> Tensor:
    """Project [..., groups, K] using a flat [groups * N, K] weight."""
    weight, _ = resolve_projection("torchao_ascend", linear, x, allow_linear_subclass=True)
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    groups = getattr(linear, "n_groups", 0)
    if groups <= 0 or weight.ndim != 2 or weight.shape[0] % groups:
        raise ValueError(f"weight shape {tuple(weight.shape)} is incompatible with n_groups={groups}.")
    k, n = weight.shape[1], weight.shape[0] // groups
    if not k or not n or x.ndim < 2 or x.shape[-2:] != (groups, k):
        raise ValueError(f"Expected input shape [..., {groups}, {k}] and positive per-group dimensions.")
    bias = linear.bias
    if bias is not None:
        if bias.shape != (groups * n,):
            raise ValueError("Grouped linear bias must have shape [n_groups * out_per_group].")
        bias = _bf16(bias, x.device).reshape(groups, n)
    project = grouped_projection(
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        grad_dtype=grad_dtype,
        block_size=block_size,
        act_dtype=act_dtype,
    )
    # Pack each head group's rows together. Empty batches have all-zero ends.
    rows = x.numel() // (groups * k)
    ends = torch.arange(1, groups + 1, device=x.device, dtype=torch.int64) * rows
    tokens = x.movedim(-2, 0).reshape(groups * rows, k).contiguous()
    out = project(tokens, weight.reshape(groups, n, k).transpose(1, 2), ends)
    out = out.reshape(groups, rows, n).transpose(0, 1).reshape(*x.shape[:-2], groups, n)
    return out if bias is None else out + bias
