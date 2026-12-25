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

"""Reload DSV4.1's local BF16 experts into their captured FRACTAL_NZ buffer."""

import re

import torch
import torch_npu
from acl.rt import memcpy

from verl.utils.dsv41_topology import ENGRAM_HEADS, EXPERTS, LAYERS, ExpertPartition

FRACTAL_NZ = 29
SAMPLE_COUNT = 64


def _check_nz_storage(value):
    if (
        len(value.shape) != 3
        or value.shape[0] <= 0
        or EXPERTS % value.shape[0]
        or tuple(value.shape) not in ExpertPartition(EXPERTS // value.shape[0]).packed_shapes.values()
        or value.dtype != torch.bfloat16
        or value.device.type != "npu"
        or int(torch_npu.get_npu_format(value)) != FRACTAL_NZ
        or value.storage_offset()
        or value.untyped_storage().nbytes() != value.nbytes
    ):
        raise ValueError(f"Unsupported packed BF16 NZ layout: {value.shape}")


def _nz_offset(index, rows, cols):
    # For 16-aligned shapes, tiles are column-major, elements within a tile row-major.
    expert, within = divmod(index, rows * cols)
    row, col = divmod(within, cols)
    tile = (col // 16) * (rows // 16) + row // 16
    return expert * rows * cols + tile * 256 + (row % 16) * 16 + col % 16


def _sample_stride(value):
    return value.numel() // (SAMPLE_COUNT + 3)


def read_nz_samples(value):
    _check_nz_storage(value)
    stride = _sample_stride(value)
    element_size = value.element_size()
    result = torch.empty(SAMPLE_COUNT, dtype=value.dtype, device="cpu")
    torch.npu.current_stream(value.device).synchronize()
    for i in range(SAMPLE_COUNT):
        index = i * stride
        offset = _nz_offset(index, *value.shape[-2:])
        source = value.data_ptr() + offset * element_size
        dest = result.data_ptr() + i * element_size
        rc = memcpy(dest, element_size, source, element_size, 2)  # ACL_MEMCPY_DEVICE_TO_HOST
        if rc:
            raise RuntimeError(f"Device-to-host sample read failed at logical index {index}: {rc}")
    return result


@torch.no_grad()
def reload_experts(target, source, *, sample):
    # For these two aligned shapes there is no NZ padding. Each expert is one
    # contiguous span of the physical target. A logical target[i].copy_(...) on
    # this NPU backend does not write the correct NZ values.
    _check_nz_storage(target)
    if (
        tuple(source.shape) != (target.size(0), target.size(2), target.size(1))
        or source.device != target.device
        or source.dtype != target.dtype
    ):
        raise ValueError(f"Unsupported packed NZ expert layout: {source.shape} -> {target.shape}")

    span = target.nbytes // target.size(0)
    elements = span // target.element_size()
    stride = _sample_stride(target)
    samples = []
    stream = torch.npu.current_stream(target.device)
    for i in range(target.size(0)):
        transposed = source[i : i + 1].transpose(1, 2).contiguous()
        if sample:
            # Sample the same 64 logical offsets before and after the raw NZ copy.
            start = i * elements
            offset = (-start) % stride
            stop = min(elements, SAMPLE_COUNT * stride - start)
            if offset < stop:
                samples.append(transposed.view(-1)[offset:stop:stride].cpu().contiguous())
        packed = torch_npu.npu_format_cast(transposed, FRACTAL_NZ)
        if packed.untyped_storage().nbytes() != span or packed.storage_offset():
            raise RuntimeError("Unexpected physical size or offset of one NZ expert")
        # ACL's blocking device-to-device copy sees completed Torch operations.
        # Its destination is a byte range of the existing captured allocation.
        stream.synchronize()
        status = memcpy(target.data_ptr() + span * i, span, packed.data_ptr(), span, 3)
        if status:
            raise RuntimeError(f"ACL device-to-device copy failed for expert {i}: {status}")
        del transposed, packed
    if sample:
        data = torch.cat(samples)
        if data.numel() != SAMPLE_COUNT:
            raise RuntimeError(f"Expected {SAMPLE_COUNT} expert samples, got {data.numel()}")
        return data.view(torch.uint8)


_PACKED = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.experts\.(gate_up_proj|down_proj)\.ep(\d+)$")


class PackedExpertReload:
    """One colocated update. Validate rank ownership and retain the captured NZ allocations."""

    def __init__(self, model):
        from vllm.distributed import get_dp_group, get_engram_dp_size, get_ep_group, get_tp_group

        ep = get_ep_group()
        partition = ExpertPartition(ep.world_size)
        partition.check_colocation(get_tp_group().world_size, get_dp_group().world_size, ep.world_size)
        edp = get_engram_dp_size()
        if edp < 1 or ENGRAM_HEADS % edp or ep.world_size % edp:
            raise ValueError(f"Incompatible Engram DP{edp} for {ENGRAM_HEADS} hash heads")
        self.first = partition.first(ep.rank_in_group)
        packed_shapes = partition.packed_shapes
        self.targets = {}
        self.received = {}
        self.modules = []
        self.model = model
        for name, weight in model.named_parameters():
            suffix = name.rsplit(".", 1)[-1]
            if suffix not in packed_shapes:
                continue
            layer = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            projection = "gate_up_proj" if suffix == "w13_weight" else "down_proj"
            _check_nz_storage(weight)
            if tuple(weight.shape) != packed_shapes[suffix]:
                raise ValueError(f"Expected BF16 NZ experts at {name}")
            key = (layer, projection)
            if key in self.targets or not 0 <= layer < LAYERS:
                raise ValueError(f"Unexpected expert layer at {name}")
            self.targets[key] = (name, weight.data_ptr())
            if suffix == "w13_weight":
                module = model.get_submodule(name.rsplit(".", 1)[0])
                slots = [
                    module._map_global_expert_id_to_local_expert_id(self.first + i) for i in range(partition.local)
                ]
                if slots != list(range(partition.local)):
                    raise ValueError(f"Noncontiguous EP mapping at {name}")
                self.modules.append(module)
        if len(self.targets) != LAYERS * len(packed_shapes):
            raise ValueError(
                f"Expected {LAYERS * len(packed_shapes)} packed expert parameters, found {len(self.targets)}"
            )

    def consume(self, weights):
        dense = []
        for name, weight in weights:
            match = _PACKED.search(name)
            if match is None:
                if ".ffn.experts." in name:
                    raise ValueError(f"Expected packed expert key, got {name}")
                dense.append((name, weight))
                continue
            layer, projection, first = match.groups()
            key = (int(layer), projection)
            if int(first) != self.first or key in self.received or key not in self.targets:
                raise ValueError(f"Unexpected expert key {name} for shard starting at {self.first}")
            target = self.model.get_parameter(self.targets[key][0])
            self.received[key] = reload_experts(target, weight, sample=key[0] in (0, 1, 14, 39))
        return dense

    def finish(self, postprocess, model_config, device):
        if self.received.keys() != self.targets.keys():
            raise RuntimeError(f"Incomplete expert sync: {self.targets.keys() - self.received.keys()}")
        # vLLM still needs to postprocess dense weights. Routed experts already have their final layout.
        methods = [module.quant_method for module in self.modules]
        try:
            for module in self.modules:
                module.quant_method = None
            postprocess(self.model, model_config, device)
        finally:
            for module, method in zip(self.modules, methods, strict=True):
                module.quant_method = method
        for key, (name, address) in self.targets.items():
            value = self.model.get_parameter(name)
            _check_nz_storage(value)
            if value.data_ptr() != address:
                raise RuntimeError(f"Captured NZ allocation changed for {name}")
            if self.received[key] is not None:
                samples = read_nz_samples(value)
                if not torch.equal(samples.view(torch.uint8), self.received[key]):
                    raise RuntimeError(f"Expert reload verification failed at {name}")
