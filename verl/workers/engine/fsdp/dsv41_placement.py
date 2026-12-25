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

"""Temporary routing placement for resident DSV4.1 Actor and independent Old log-probs."""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard

from verl.utils.dsv41_topology import EXPERTS, LAYERS, ExpertPartition


def read_layout(path):
    """JSON rows map each physical expert slot to its original logical expert ID."""
    layout = np.asarray(json.loads(Path(path).read_text()))
    if (
        layout.shape != (LAYERS, EXPERTS)
        or layout.dtype.kind not in "iu"
        or not np.all(np.sort(layout, axis=1) == np.arange(EXPERTS))
    ):
        raise ValueError(f"Expected {LAYERS} rows of {EXPERTS} distinct expert IDs")
    return layout


def transfer_plan(destinations, rank, partition):
    """Return send order, input and output splits, and destination-local row order."""
    owners = destinations // partition.local
    send_to = owners.reshape(partition.world, partition.local)[rank]
    sources = np.flatnonzero(owners == rank)
    return (
        np.argsort(send_to, kind="stable").tolist(),
        np.bincount(send_to, minlength=partition.world).tolist(),
        np.bincount(sources // partition.local, minlength=partition.world).tolist(),
        np.argsort(destinations[sources] % partition.local).tolist(),
    )


def _local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _ep_group(param, partition):
    dims = [
        i
        for i, p in enumerate(param.placements)
        if isinstance(p, Shard) and p.dim == 0 and param.device_mesh.size(i) > 1
    ]
    if len(dims) != 1 or param.device_mesh.size(dims[0]) != partition.world:
        raise ValueError("Expert placement needs a single EP shard dimension spanning the world")
    return param.device_mesh.get_group(dims[0])


def _map_router(ids, calls, index):
    def remap(module, inputs):
        hidden, logical, weights, *rest = inputs
        if logical.dtype not in (torch.int32, torch.int64) or weights.shape != logical.shape:
            raise ValueError("Expected (hidden, integer expert IDs, weights) on the DSV4.1 expert module")
        calls[index] += 1
        physical = ids.index_select(0, logical.reshape(-1).long()).view_as(logical).to(logical.dtype)
        return hidden, physical, weights, *rest

    return remap


def _matrices(layer, gradients, partition):
    for param in (layer.gate_up_proj, layer.down_proj):
        tensor = param.grad if gradients else param
        if tensor is None:
            raise RuntimeError("Missing gradient in inverse expert placement")
        value = _local(tensor.detach())
        if (
            value.shape[0] != partition.local
            or value.shape != _local(param).shape
            or value.device.type != "npu"
            or value.dtype not in (torch.float32, torch.bfloat16)
            or value.dtype != param.dtype
        ):
            raise ValueError(f"Expected {partition.local} resident expert shards in the original storage dtype")
        yield value


@torch.no_grad()
def _exchange(layers, destinations, group, partition, gradients=False):
    rank = dist.get_rank(group)
    for i, layer in enumerate(layers):
        order, send, receive, restore = transfer_plan(destinations[i], rank, partition)
        device = layer.gate_up_proj.device
        outgoing = torch.tensor(order, device=device)
        incoming = torch.tensor(restore, device=device)
        for value in _matrices(layer, gradients, partition):
            src = value.index_select(0, outgoing).contiguous().view(partition.local, -1)
            dst = torch.empty_like(src)
            dist.all_to_all_single(dst, src, output_split_sizes=receive, input_split_sizes=send, group=group)
            value.copy_(dst.index_select(0, incoming).view_as(value))
            del dst, src
        if (i + 1) % 4 == 0:
            torch.npu.synchronize(device)


@torch.no_grad()
def _samples(layers, group, partition, physical, gradients=False):
    # Gather only a sample per expert and restore logical order before comparing.
    samples = []
    for layer in layers:
        for tensor in _matrices(layer, gradients, partition):
            stride = max(1, tensor.numel() // (partition.local * 64))
            samples.append(tensor.reshape(partition.local, -1)[:, ::stride][:, :64].float())
    local = torch.stack(samples).flatten()
    all_samples = local.new_empty(partition.world * local.numel())
    dist.all_gather_into_tensor(all_samples, local, group=group)
    rows = all_samples.cpu().view(partition.world, LAYERS, 2, partition.local, 64).permute(1, 0, 3, 2, 4)
    rows = rows.reshape(LAYERS, EXPERTS, 2, 64)
    return rows if physical is None else rows[torch.arange(LAYERS)[:, None], torch.from_numpy(physical)]


@contextmanager
def placed_experts(engine, path, forward_only):
    """Return weights and gradients to checkpoint order before clipping or optimizer access."""
    plan = engine.fsdp_turbo_config.distributed.ep_plan
    if (
        engine.engine_config.forward_only
        or getattr(engine, "_staged_experts", None) is not None
        or engine.engine_config.offload_policy
        or plan.dispatcher != "chunkmoe"
        or plan.moe_num_chunks != 8
        or not plan.chunk_moe_recompute
        or plan.fixed_router
        or plan.enable_ep_balance
    ):
        raise ValueError("Expert placement requires a resident Actor with eight recomputed MoE chunks")
    layers = [m for name, m in engine.module.named_modules() if name.endswith(".ffn.experts")]
    if len(layers) != LAYERS:
        raise ValueError("Unexpected expert layer count")
    partition = ExpertPartition(dist.get_world_size(), EXPERTS)
    group = _ep_group(layers[0].gate_up_proj, partition)
    rank = dist.get_rank(group)
    for layer in layers:
        if list(layer.local_expert_indices) != list(range(rank * partition.local, (rank + 1) * partition.local)):
            raise ValueError("Expected contiguous local expert IDs")
    if any(_ep_group(p, partition) is not group for layer in layers for p in (layer.gate_up_proj, layer.down_proj)):
        raise ValueError("Expert tensors must use a common group")
    original = read_layout(path)
    physical = np.argsort(original, axis=1)
    device = layers[0].gate_up_proj.device
    ids = torch.tensor(physical, dtype=torch.int32, device=device)
    common = ids.clone()
    dist.broadcast(common, src=dist.get_global_rank(group, 0), group=group)
    mismatch = (ids != common).any().int()
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=group)
    if mismatch.item():
        raise RuntimeError("Ranks supplied different expert placements")
    before = _samples(layers, group, partition, None)
    if not torch.isfinite(before).all():
        raise RuntimeError("Invalid expert weight samples before placement")
    calls = [0] * LAYERS
    handles = []
    # An exception poisons this engine. Never launch recovery collectives on
    # a failed group or export an incompletely restored checkpoint.
    engine._ep_placement_active = True
    try:
        _exchange(layers, physical, group, partition)
        if not torch.equal(before, _samples(layers, group, partition, physical)):
            raise RuntimeError("Expert weight samples changed during placement")
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(_map_router(ids[i], calls, i)))
        yield
        torch.npu.synchronize(device)
        if min(calls) < 1 or len(set(calls)) != 1 or (not forward_only and calls[0] % 2):
            raise RuntimeError("Unexpected expert dispatch count")
        if not forward_only:
            grad = _samples(layers, group, partition, physical, gradients=True)
            _exchange(layers, original, group, partition, gradients=True)
        _exchange(layers, original, group, partition)
        if not torch.equal(before, _samples(layers, group, partition, None)):
            raise RuntimeError("Expert weight order was not restored")
        if not forward_only and not torch.equal(grad, _samples(layers, group, partition, None, gradients=True)):
            raise RuntimeError("Expert gradient order was not restored")
    finally:
        for handle in handles:
            handle.remove()

    engine._ep_placement_active = False
