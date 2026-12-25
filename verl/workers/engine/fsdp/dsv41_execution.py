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

"""Optional per-thread CPU affinity and per-call Ref HBM cache for colocated TP1."""

import logging
import os
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
_cache_guard = threading.Lock()


def _cpus(path):
    cpus = set()
    for part in (path / "cpulist").read_text().strip().split(","):
        if part:
            bounds = part.split("-")
            cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return cpus


def _memory_kb(path):
    for line in (path / "meminfo").read_text().splitlines():
        if "MemTotal:" in line:
            return int(line.split()[-2])
    return 0


@lru_cache(maxsize=1)
def _auto_nodes(local_size):
    """Select memory-bearing CPU domains once, before narrowing the caller mask."""
    allowed = os.sched_getaffinity(0)
    weights = {}
    for path in Path("/sys/devices/system/node").glob("node[0-9]*"):
        cpus = _cpus(path)
        memory = _memory_kb(path)
        if cpus and cpus <= allowed and memory:
            weights[int(path.name[4:])] = memory
    if not weights:
        logger.warning("No whole memory-backed NUMA domain available, leaving affinity unchanged")
        return ()
    # Distribute local ranks by capacity. Never assign ranks to memoryless domains.
    nodes = []
    cumulative = 0
    for node in sorted(weights):
        cumulative += weights[node]
        boundary = round(cumulative * local_size / sum(weights.values()))
        nodes.extend([node] * (boundary - len(nodes)))
    return tuple(nodes)


def bind_training_thread():
    """Bind the calling thread only, using the ordered list of local NUMA node IDs."""
    mapping = os.getenv("VERL_DSV41_NUMA_NODES")
    if not mapping or os.getenv("VERL_DSV41_TP1") != "1":
        return
    local_size = int(os.environ.get("RAY_LOCAL_WORLD_SIZE", "0"))
    if local_size <= 0:
        raise ValueError("Missing number of ranks per Ray host")
    nodes = _auto_nodes(local_size) if mapping == "auto" else tuple(int(v) for v in mapping.split(","))
    if not nodes and mapping == "auto":
        return
    if len(nodes) != local_size or min(nodes) < 0 or torch.distributed.get_world_size() % local_size:
        raise ValueError("TP1 affinity requires one NUMA ID per local rank on equal-sized nodes")
    rank = torch.distributed.get_rank()
    node = nodes[rank % local_size]
    path = Path("/sys/devices/system/node") / f"node{node}"
    if not _memory_kb(path):
        raise RuntimeError(f"No memory on NUMA node {node}")
    cpus = _cpus(path)
    allowed = os.sched_getaffinity(0)
    if not cpus or not cpus <= allowed:
        raise RuntimeError(f"NUMA node {node} outside allowed CPU set on rank {rank}")
    if cpus != allowed:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != cpus:
            raise RuntimeError(f"CPU binding failed on rank {rank}")
        logger.info("DSV4.1 rank %d bound caller to NUMA node %d", rank, node)


@contextmanager
def cache_ref_experts(module, count):
    """Reuse only unmodified, single-shard Ref expert inputs, on the same NPU stream."""
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

    experts = [m for name, m in module.named_modules() if name.endswith(".ffn.experts")]
    if not 0 < count <= len(experts):
        raise ValueError(f"Expected a Ref cache layer count in [1, {len(experts)}]")
    # FSDP2 has no per-instance hook for staging the input of an offloaded
    # parameter. Restrict the scoped getter to this thread and these Ref modules.
    selected = set(experts[:count])
    owner = threading.get_ident()
    cache = {}
    hits = 0

    def get(param):
        nonlocal hits
        if threading.get_ident() != owner or param._module_info.module not in selected:
            return original.fget(param)
        if (
            param._module_info.param_name not in ("gate_up_proj", "down_proj")
            or not param.offload_to_cpu
            or param.sharded_state.name != "SHARDED"
            or param.mesh_info.shard_mesh_size != 1
            or hasattr(param._sharded_local_tensor, "fsdp_pre_all_gather")
        ):
            return original.fget(param)
        x = param._sharded_param_data
        if x.device.type != "cpu" or x.dtype != torch.bfloat16 or x.is_inference():
            return original.fget(param)
        signature = (x.data_ptr(), x._version, x.shape, x.dtype, param.param_dtype, param.device)
        stream = torch.npu.current_stream()
        if param in cache:
            saved, result, source = cache[param]
            if signature == saved and stream == source:
                hits += 1
                return result
            return original.fget(param)
        result = original.fget(param)
        if len(result) == 1 and result[0].device.type == "npu" and result[0].nbytes == x.nbytes:
            cache[param] = signature, result, stream
        return result

    if not _cache_guard.acquire(blocking=False):
        raise RuntimeError("Overlapping Ref cache contexts are unsupported")
    try:
        original = FSDPParam.all_gather_inputs
        FSDPParam.all_gather_inputs = original.getter(get)
        try:
            yield
        finally:
            FSDPParam.all_gather_inputs = original
            size = len(cache)
            cache.clear()
            if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                logger.info("DSV4.1 Ref cache released %d tensors after %d hits", size, hits)
    finally:
        _cache_guard.release()
