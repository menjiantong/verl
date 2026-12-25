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

"""Contract tests for the four-node DSV4.1 TP1 recipe, without starting Ray or importing the accelerator stack."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from verl.utils.dsv41_topology import ExpertPartition

ROOT = Path(__file__).resolve().parents[3]
UTILS = ROOT / "verl/workers/rollout/vllm/utils"


class TP1Test(unittest.TestCase):
    def test_staging_round_trip_preserves_optimizer_parameters(self):
        for world, dtype in ((64, "bfloat16"), (96, "float32"), (128, "float32")):
            with self.subTest(world=world):
                self._check_staging(world, dtype)

    def _check_staging(self, world, dtype):
        path = ROOT / "verl/workers/engine/fsdp/dsv41_expert_staging.py"
        torch = MagicMock()
        torch.no_grad.return_value = lambda fn: fn
        torch.device.side_effect = lambda name, *args: name
        with patch.dict(sys.modules, {"torch": torch}):
            staging = runpy.run_path(str(path))

        local = ExpertPartition(world).local
        master = getattr(torch, dtype)

        class Experts:
            def __init__(self):
                self.params = {key: MagicMock() for key in ("gate_up_proj", "down_proj")}
                for p in self.parameters():
                    p.shape = (384, 1, 1)
                    p.to_local.return_value = SimpleNamespace(device="npu", dtype=master, shape=(local, 1, 1))

            def named_parameters(self):
                return self.params.items()

            def parameters(self):
                return self.params.values()

            def to(self, target, non_blocking):
                for p in self.parameters():
                    p.to_local().device = target

        modules = [(f"layers.{i}.ffn.experts", Experts()) for i in range(40)]
        turbo = SimpleNamespace(
            distributed=SimpleNamespace(expert_parallel_size=world), model=SimpleNamespace(torch_dtype=master)
        )
        engine = SimpleNamespace(module=SimpleNamespace(named_modules=lambda: iter(modules)), fsdp_turbo_config=turbo)
        params = [p for _, module in modules for p in module.parameters()]
        staging["stage_for_rollout"](engine)
        self.assertTrue(all(p.to_local().device == "cpu" for p in params))
        with self.assertRaises(RuntimeError):
            staging["stage_for_rollout"](engine)
        staging["restore_before_compute"](engine)
        self.assertIsNone(engine._staged_experts)
        self.assertTrue(all(p.to_local().device == "npu" for p in params))
        self.assertEqual(params, [p for _, module in modules for p in module.parameters()])
        del modules[0]
        with self.assertRaises(RuntimeError):
            staging["stage_for_rollout"](engine)

    def test_engram_requires_shared_frozen_storage(self):
        path = ROOT / "verl/workers/engine/fsdp/dsv41_expert_staging.py"
        with patch.dict(sys.modules, {"torch": MagicMock()}):
            check = runpy.run_path(str(path))["check_shared_tables"]

        def model(address, trainable=False):
            def table(layer):
                w = SimpleNamespace(
                    device=SimpleNamespace(type="cpu"),
                    shape=(6, 4),
                    dtype="bf16",
                    requires_grad=trainable,
                    data_ptr=lambda: address + layer,
                )
                return SimpleNamespace(layer_id=layer, uses_host_offload=True, _shared_hit=True, weight=w)

            return SimpleNamespace(modules=lambda: [table(0), table(1)])

        check(model(10), model(10))
        with self.assertRaises(RuntimeError):
            check(model(10), model(20))
        with self.assertRaises(RuntimeError):
            check(model(10), model(10, trainable=True))

    def test_nz_offsets_cover_each_tile_once(self):
        stubs = {"torch": MagicMock(), "torch_npu": MagicMock(), "acl.rt": MagicMock()}
        with patch.dict(sys.modules, stubs):
            offset = runpy.run_path(str(UTILS / "dsv41_tp1.py"))["_nz_offset"]
        # Simulate the tiling independently of the production address calculation.
        logical = [
            (expert * 32 + row) * 48 + column + j
            for expert in range(2)
            for column in range(0, 48, 16)
            for row in range(32)
            for j in range(16)
        ]
        for physical, index in enumerate(logical):
            self.assertEqual(offset(index, 32, 48), physical)

    def test_device_sample_failure_is_reported(self):
        acl = MagicMock()
        acl.memcpy.return_value = 7
        npu = MagicMock()
        npu.get_npu_format.return_value = 29
        torch = MagicMock()
        value = MagicMock(shape=(6, 2304, 5120), dtype=torch.bfloat16, nbytes=1024)
        value.device.type = "npu"
        value.storage_offset.return_value = 0
        value.untyped_storage.return_value.nbytes.return_value = 1024
        value.numel.return_value = 6 * 2304 * 5120
        with patch.dict(sys.modules, {"torch": torch, "torch_npu": npu, "acl.rt": acl}):
            read = runpy.run_path(str(UTILS / "dsv41_tp1.py"))["read_nz_samples"]
            with self.assertRaisesRegex(RuntimeError, "logical index 0: 7"):
                read(value)
            value.storage_offset.return_value = 1
            with self.assertRaises(ValueError):
                read(value)

    def test_expert_ownership_and_stable_address(self):
        for world in (64, 96, 128):
            with self.subTest(world=world):
                self._check_reload(world)

    def _check_reload(self, world):
        local = 384 // world
        first = 5 * local
        # Stub the hardware copy, exercise the routing and completion checks.
        group = MagicMock()
        group.get_tp_group.return_value.world_size = 1
        group.get_dp_group.return_value.world_size = group.get_ep_group.return_value.world_size = world
        group.get_ep_group.return_value.rank_in_group = 5
        group.get_engram_dp_size.return_value = 8
        npu = MagicMock()
        npu.get_npu_format.return_value = 29
        stubs = {"torch": MagicMock(), "torch_npu": npu, "acl.rt": MagicMock(), "vllm.distributed": group}
        params = {}
        modules = {}
        keys = []
        for i in range(40):
            prefix = f"model.layers.{i}.mlp.experts"
            modules[prefix] = SimpleNamespace(
                quant_method=True, _map_global_expert_id_to_local_expert_id=lambda x: x - first
            )
            for name, suffix in (("gate_up_proj", "w13_weight"), ("down_proj", "w2_weight")):
                shape = (local, 5120, 4608) if suffix == "w13_weight" else (local, 2304, 5120)
                params[prefix + "." + suffix] = SimpleNamespace(
                    shape=shape,
                    data_ptr=lambda: 17,
                    dtype=stubs["torch"].bfloat16,
                    device=SimpleNamespace(type="npu"),
                    nbytes=512,
                    storage_offset=lambda: 0,
                    untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 512),
                )
                keys.append((f"model.layers.{i}.ffn.experts.{name}.ep{first}", object()))
        model = SimpleNamespace(
            named_parameters=params.items, get_submodule=modules.__getitem__, get_parameter=params.__getitem__
        )
        with patch.dict(sys.modules, stubs):
            cls = runpy.run_path(str(UTILS / "dsv41_tp1.py"))["PackedExpertReload"]
            reload = cls(model)
        with patch.dict(cls.consume.__globals__, reload_experts=lambda *args, **kwargs: None):
            with self.assertRaises(ValueError):
                reload.consume([("model.layers.0.ffn.experts.gate_up_proj.ep36", None)])
            reload.consume(keys[:1])
            with self.assertRaises(ValueError):
                reload.consume(keys[:1])
            with self.assertRaises(RuntimeError):
                reload.finish(MagicMock(), None, None)
            dense = [("model.head.weight", object())]
            self.assertEqual(reload.consume(keys[1:] + dense), dense)
            with self.assertRaisesRegex(RuntimeError, "postprocess"):
                reload.finish(MagicMock(side_effect=RuntimeError("postprocess")), None, None)
            self.assertTrue(all(m.quant_method for m in modules.values()))
            reload.finish(MagicMock(), None, None)
            self.assertTrue(all(m.quant_method for m in modules.values()))
            next(iter(params.values())).data_ptr = lambda: 18
            with self.assertRaises(RuntimeError):
                reload.finish(MagicMock(), None, None)


if __name__ == "__main__":
    unittest.main()
