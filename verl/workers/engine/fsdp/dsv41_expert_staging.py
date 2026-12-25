# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Move only the actor's routed expert shards across the colocated rollout boundary."""

import gc
from ctypes import CDLL

import torch

from verl.utils.dsv41_topology import EXPERTS, LAYERS, ExpertPartition


def resolve_actor_dtype(model, model_dtype):
    """Propagate the Actor precision to the adapter unless an explicit setting conflicts."""
    if model_dtype not in ("fp32", "bf16"):
        raise ValueError(f"Unsupported DSV4.1 TP1 master dtype {model_dtype!r}")
    configured = model.get("torch_dtype")
    if configured is None:
        model["torch_dtype"] = model_dtype
    elif configured != model_dtype:
        raise ValueError(f"Actor model_dtype={model_dtype} conflicts with turbo_config.model.torch_dtype={configured}")


def check_precision(module, config, model_dtype, *, check_grads=False):
    """Check actual shards before any staging, and gradients before the optimizer."""
    planned = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(model_dtype)
    policy = config.distributed.fsdp_plan
    if (
        planned is None
        or config.model.torch_dtype != planned
        or policy.param_dtype != "bf16"
        or policy.reduce_dtype != "fp32"
    ):
        raise ValueError(f"DSV4.1 inconsistent precision for {model_dtype=} and BF16 compute / FP32 reduction")
    checked = 0
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.dtype != planned:
            raise RuntimeError(f"DSV4.1 expected {planned} master storage at {name}, got {p.dtype}")
        if check_grads:
            if p.grad is None:
                continue
            if p.grad.dtype != planned:
                raise RuntimeError(f"Unexpected optimizer gradient at {name}: {p.grad.dtype}")
        checked += 1
    if not checked:
        raise RuntimeError("No trainable parameters or gradients available for precision validation")
    return checked


def rollout_copy(value, device):
    """Convert only the export stream, never the parameter referenced by AdamW."""
    dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
    return value.detach().to(device=device, dtype=dtype, non_blocking=False)


def stage_for_rollout(engine):
    if getattr(engine, "_ep_placement_active", False):
        raise RuntimeError("Cannot offload remapped experts")
    if getattr(engine, "_staged_experts", None) is not None:
        raise RuntimeError("The previous rollout still owns this actor's expert staging state")
    experts = [module for name, module in engine.module.named_modules() if name.endswith(".ffn.experts")]
    config = engine.fsdp_turbo_config
    partition = ExpertPartition(config.distributed.expert_parallel_size)
    if len(experts) != LAYERS:
        raise RuntimeError(f"Expected {LAYERS} routed expert modules on the actor")
    device = torch.device("npu", torch.npu.current_device())
    for module in experts:
        params = dict(module.named_parameters())
        if set(params) != {"gate_up_proj", "down_proj"}:
            raise ValueError(f"Unexpected routed expert parameters {list(params)}")
        for weight in params.values():
            local = weight.to_local()
            if (
                local.device != device
                or local.dtype != config.model.torch_dtype
                or local.dtype not in (torch.float32, torch.bfloat16)
                or weight.shape[0] != EXPERTS
                or local.shape[0] != partition.local
            ):
                raise ValueError(f"Unexpected expert shard {local.device}, {local.dtype}, {local.shape}")
            del local
    state = (experts, device)
    _transfer(state, "cpu")
    engine._staged_experts = state


def restore_before_compute(engine):
    state = getattr(engine, "_staged_experts", None)
    if state is not None:
        _transfer(state, state[1])
        engine._staged_experts = None


@torch.no_grad()
def _transfer(state, target):
    modules, device = state
    torch.npu.synchronize(device)
    original = [p for module in modules for p in module.parameters()]
    # Complete each device-to-host copy before releasing its source storage.
    # Host-to-device restore still synchronizes after all copies have been queued.
    non_blocking = target != "cpu"
    for module in modules:
        module.to(target, non_blocking=non_blocking)
    torch.npu.synchronize(device)
    if target == "cpu":
        torch.npu.empty_cache()
    target_device = torch.device(target)
    for module in modules:
        if any(p.to_local().device != target_device for p in module.parameters()):
            raise RuntimeError(f"Routed expert shard failed to move to {target_device}")
    moved = (p for module in modules for p in module.parameters())
    if not all(previous is current for previous, current in zip(original, moved, strict=True)):
        raise RuntimeError("Expert migration replaced a parameter held by the optimizer")


def release_host_cache():
    """Give back idle host pages at the boundaries of weight transfer."""
    gc.collect()
    torch.npu.host_empty_cache()
    trim = getattr(CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)


def check_shared_tables(actor, ref):
    """Check that the two frozen EP table shards alias the same host storage."""

    def tables(model):
        return {m.layer_id: m for m in model.modules() if getattr(m, "uses_host_offload", False)}

    a, b = tables(actor), tables(ref)
    if a.keys() != b.keys() or len(a) != 2:
        raise RuntimeError(f"DSV4.1 TP1 expected matching Engram layers: {list(a)}, {list(b)}")
    for layer, table in a.items():
        lhs, rhs = table.weight, b[layer].weight
        if (
            not table._shared_hit
            or lhs.requires_grad
            or rhs.requires_grad
            or lhs.device.type != "cpu"
            or lhs.data_ptr() != rhs.data_ptr()
            or lhs.shape != rhs.shape
            or lhs.dtype != rhs.dtype
        ):
            raise RuntimeError(f"Expected a shared frozen Engram host table for layer {layer}")
