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

"""Ascend GeGLU projections with the same precision recipes as the standard gated MLP."""

from torch import Tensor, nn

from ..standard.torchao_ascend import wrapper as _standard_wrapper
from .eager import TANH_GELU


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    input_dtype: str | None = None,
    weight_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    act_dtype: str | None = None,
    activation: str = "gelu_pytorch_tanh",
) -> Tensor:
    """Run all three low-precision projections with the GeGLU variant's fixed GELU-tanh."""
    if activation not in TANH_GELU:
        raise ValueError(f"gated_mlp/geglu/torchao_ascend requires tanh-approximate GELU, got {activation!r}.")
    return _standard_wrapper(
        mlp,
        x,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        grad_dtype=grad_dtype,
        block_size=block_size,
        act_dtype=act_dtype,
        activation="gelu_pytorch_tanh",
    )
