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

"""Portable regression checks for TP1 precision, sizing and CPU affinity."""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from verl.utils.dsv41_topology import ExpertPartition

FSDP = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp"
staging = SimpleNamespace(**runpy.run_path(str(FSDP / "dsv41_expert_staging.py")))
execution = SimpleNamespace(**runpy.run_path(str(FSDP / "dsv41_execution.py")))


class TopologyTest(unittest.TestCase):
    def test_equal_shards(self):
        for world, local in ((32, 12), (64, 6), (96, 4), (128, 3), (192, 2)):
            part = ExpertPartition(world)
            self.assertEqual(part.local, local)
            self.assertEqual(part.first(world - 1) + local, 384)
            self.assertEqual(part.packed_shapes["w13_weight"], (local, 5120, 4608))
            self.assertEqual(part.packed_shapes["w2_weight"], (local, 2304, 5120))
            part.check_colocation(1, world, world)
            for args in ((2, world, world), (1, world // 2, world), (1, world, world // 2)):
                with self.assertRaises(ValueError):
                    part.check_colocation(*args)
            for rank in (-1, world):
                with self.assertRaises(ValueError):
                    part.first(rank)
        for world in (0, -1, 80, 112, 256):
            with self.assertRaises(ValueError):
                ExpertPartition(world)

    def test_precision_mismatch(self):
        model = {}
        staging.resolve_actor_dtype(model, "fp32")
        self.assertEqual(model, {"torch_dtype": "fp32"})
        with self.assertRaises(ValueError):
            staging.resolve_actor_dtype(model, "bf16")
        with self.assertRaises(ValueError):
            staging.resolve_actor_dtype({}, "fp16")

    def test_fp32_optimization_after_bf16_export(self):
        for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            model = torch.nn.Linear(8, 8, bias=False, dtype=dtype)
            plan = SimpleNamespace(param_dtype="bf16", reduce_dtype="fp32")
            tc = SimpleNamespace(distributed=SimpleNamespace(fsdp_plan=plan), model=SimpleNamespace(torch_dtype=dtype))
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            address = model.weight.data_ptr()
            self.assertEqual(staging.check_precision(model, tc, name), 1)
            with self.assertRaises(RuntimeError):
                staging.check_precision(model, tc, name, check_grads=True)
            data = model.weight.detach().clone()
            model.weight.sum().backward()
            self.assertEqual(staging.check_precision(model, tc, name, check_grads=True), 1)
            export = staging.rollout_copy(model.weight, "cpu")
            self.assertEqual(export.dtype, torch.bfloat16)
            self.assertFalse(export.requires_grad)
            torch.testing.assert_close(export, data.bfloat16(), atol=0, rtol=0)
            self.assertEqual(model.weight.data_ptr(), address)
            torch.testing.assert_close(model.weight, data, atol=0, rtol=0)
            opt.step()
            self.assertFalse(torch.equal(data, model.weight))
            self.assertEqual(model.weight.dtype, dtype)
            plan.reduce_dtype = "bf16"
            with self.assertRaises(ValueError):
                staging.check_precision(model, tc, name)
        self.assertEqual(staging.rollout_copy(torch.arange(4), "cpu").dtype, torch.long)

    def test_numa_capacity_and_mask(self):
        auto = execution._auto_nodes
        nodes = [Path(f"node{i}") for i in range(4)]
        weights = dict(zip(nodes, (1, 0, 3, 5), strict=True))
        masks = dict(zip(nodes, ({0}, {1}, {2}, {3, 4}), strict=True))
        auto.cache_clear()
        self.addCleanup(auto.cache_clear)
        with (
            patch("os.sched_getaffinity", return_value={0, 1, 2, 3}),
            patch.object(Path, "glob", return_value=nodes),
            patch.dict(auto.__wrapped__.__globals__, _memory_kb=weights.get, _cpus=masks.get),
        ):
            self.assertEqual(auto(8), (0,) * 2 + (2,) * 6)
            self.assertEqual(auto(16), (0,) * 4 + (2,) * 12)
