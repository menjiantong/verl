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

"""Check caller placement and cache lifetime without starting a distributed job."""

import os
import runpy
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

source = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp/dsv41_execution.py"
execution = SimpleNamespace(**runpy.run_path(str(source)))


class ExecutionTest(unittest.TestCase):
    def test_ref_digest_covers_offsets_and_values(self):
        from verl.trainer.ppo.v1.trainer_base import PPOTrainer

        def digest(offsets, values):
            log_probs = torch.nested.nested_tensor_from_jagged(torch.tensor(values), torch.tensor(offsets))
            return PPOTrainer._ref_digest(log_probs)

        expected = digest([0, 1, 3], [0.1, 0.2, 0.3])
        self.assertEqual(expected, digest([0, 1, 3], [0.1, 0.2, 0.3]))
        self.assertNotEqual(expected, digest([0, 2, 3], [0.1, 0.2, 0.3]))
        self.assertNotEqual(expected, digest([0, 1, 3], [0.1, 0.2, 0.4]))

    def test_batch_audit_checks_group_ids_and_length_tags(self):
        from verl.trainer.ppo.v1.dsv41_counts import dsv41_batch_metrics

        tag = {"prompt_len": 5, "response_len": 7, "seq_len": 12}
        batch = SimpleNamespace(keys=["my_prompt_0_0", "my_prompt_1_0", "other_0_0"], tags=[tag, tag, tag])
        metrics = dsv41_batch_metrics(batch, torch.tensor([5, 5, 5]), torch.tensor([7, 7, 6]), 2)
        self.assertEqual(metrics["audit/groups"], 2)
        self.assertEqual(metrics["audit/complete_groups"], 1)
        self.assertEqual(metrics["audit/bad_lengths"], 1)
        self.assertEqual(metrics["audit/response_tokens"], 20)

    def test_affinity(self):
        env = {"RAY_LOCAL_WORLD_SIZE": "16", "VERL_DSV41_TP1": "1", "VERL_DSV41_NUMA_NODES": ",".join(["0"] * 16)}
        with (
            patch.dict(os.environ, env),
            patch.object(torch.distributed, "get_world_size", return_value=64),
            patch.object(torch.distributed, "get_rank", return_value=19),
            patch.object(Path, "read_text", side_effect=["Node 0 MemTotal: 1024 kB", "1-3,5"]),
            patch("os.sched_getaffinity", side_effect=[set(range(6)), {1, 2, 3, 5}]),
            patch("os.sched_setaffinity") as bind,
        ):
            execution.bind_training_thread()
            bind.assert_called_once_with(0, {1, 2, 3, 5})

    def test_disabled_and_invalid_topology(self):
        with patch.dict(os.environ, {"VERL_DSV41_NUMA_NODES": "0", "VERL_DSV41_TP1": "0"}):
            execution.bind_training_thread()
            os.environ["VERL_DSV41_TP1"] = "1"
            with self.assertRaises(ValueError):
                execution.bind_training_thread()

    def test_cache_scope(self):
        expert = object()
        model = SimpleNamespace(named_modules=lambda: [("model.layers.0.ffn.experts", expert)])
        x = torch.zeros(8, dtype=torch.bfloat16)

        class Param:
            _module_info = SimpleNamespace(param_name="gate_up_proj", module=expert)
            _sharded_local_tensor = x
            _sharded_param_data = x
            mesh_info = SimpleNamespace(shard_mesh_size=1)
            sharded_state = SimpleNamespace(name="SHARDED")
            param_dtype = x.dtype
            offload_to_cpu = True
            device = SimpleNamespace(type="npu")

        def load(p):
            return [SimpleNamespace(device=p.device, nbytes=x.nbytes)]

        p = Param()
        previous = property(load)
        stream = SimpleNamespace(current_stream=lambda: 1)
        with patch.object(FSDPParam, "all_gather_inputs", previous), patch.object(torch, "npu", stream, create=True):
            with self.assertRaisesRegex(RuntimeError, "test failure"), execution.cache_ref_experts(model, 1):
                fetch = FSDPParam.all_gather_inputs.fget
                first = fetch(p)
                self.assertIs(fetch(p), first)
                with ThreadPoolExecutor(1) as pool:
                    self.assertIsNot(pool.submit(fetch, p).result(), first)
                stream.current_stream = lambda: 2
                self.assertIsNot(fetch(p), first)
                stream.current_stream = lambda: 1
                x.add_(1)
                self.assertIsNot(fetch(p), first)
                raise RuntimeError("test failure")
            self.assertIs(FSDPParam.all_gather_inputs, previous)
            with execution.cache_ref_experts(model, 1):
                self.assertIsNot(FSDPParam.all_gather_inputs.fget(p), first)
            with self.assertRaises(ValueError), execution.cache_ref_experts(model, 2):
                pass


if __name__ == "__main__":
    unittest.main()
