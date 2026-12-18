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


"""Ascend low-precision projections for a gated MLP via torchao-ascend."""

from torch import Tensor, nn

from ....activation import apply_activation
from ....torchao_ascend import linear_projection
from .._module import render
from .eager import CLAMP_DTYPES, ClampDtype, apply_gate_up_clamp, optional_bias


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    swiglu_limit: float | None = None,
    input_dtype: str | None = None,
    weight_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    act_dtype: str | None = None,
    activation: str = "silu",
    clamp_dtype: ClampDtype = "input",
) -> Tensor:
    """Project gate, up and down with one recipe and the requested clamp precision."""
    if clamp_dtype not in CLAMP_DTYPES:
        raise ValueError(f"clamp_dtype must be one of {CLAMP_DTYPES}, got {clamp_dtype!r}.")
    gate_w, gate_b, up_w, up_b, down_w, down_b = render(mlp, impl="torchao_ascend", activation=activation).weights
    project = linear_projection(
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        grad_dtype=grad_dtype,
        block_size=block_size,
        act_dtype=act_dtype,
    )
    gate = project(x, gate_w, optional_bias(gate_b))
    up = project(x, up_w, optional_bias(up_b))
    gate_c, up_c = apply_gate_up_clamp(gate, up, swiglu_limit, clamp_dtype)
    hidden = (apply_activation(gate_c, activation) * up_c).to(gate.dtype)
    return project(hidden, down_w, optional_bias(down_b))
