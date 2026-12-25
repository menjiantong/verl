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

"""CPU checks for invertible temporary multi-node EP placement."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

source = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp/dsv41_placement.py"
ep = SimpleNamespace(**runpy.run_path(str(source)))


def permute(rows, destinations, partition):
    """Simulate all_to_all_single including source order on the receiving ranks."""
    plans = [ep.transfer_plan(destinations, rank, partition) for rank in range(partition.world)]
    inbox = [[] for _ in plans]
    for src, (order, sends, _, _) in enumerate(plans):
        packed = rows.reshape(partition.world, partition.local)[src, order]
        for dst, batch in enumerate(np.split(packed, np.cumsum(sends)[:-1])):
            if len(batch) != plans[dst][2][src]:
                raise ValueError("Inconsistent split sizes")
            inbox[dst].extend(batch)
    return np.concatenate([np.asarray(received)[p[3]] for received, p in zip(inbox, plans, strict=True)])


class ExpertPlacementTest(unittest.TestCase):
    def test_roundtrip(self):
        rows = np.arange(ep.EXPERTS)
        layout = np.random.default_rng(42).permutation(rows)
        for world in (64, 96, 128):
            with self.subTest(world=world):
                partition = ep.ExpertPartition(world)
                shuffled = permute(rows, np.argsort(layout), partition)
                np.testing.assert_array_equal(shuffled, layout)
                np.testing.assert_array_equal(permute(shuffled, layout, partition), rows)
                np.testing.assert_array_equal(permute(shuffled * 7 + 4, layout, partition), rows * 7 + 4)

    def test_invalid_layout(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "layout.json"
            ids = np.tile(np.arange(ep.EXPERTS), (ep.LAYERS, 1))
            ids[3, -1] = 0
            path.write_text(json.dumps(ids.tolist()))
            with self.assertRaises(ValueError):
                ep.read_layout(path)

    def test_router(self):
        ids = torch.tensor([1, 2, 0], dtype=torch.int32)
        calls = [0]
        hook = ep._map_router(ids, calls, 0)
        hidden = torch.randn(1, 8)
        indices = torch.tensor([[2, 1]], dtype=torch.long)
        weights = torch.randn(1, 2)
        x, mapped, scores = hook(None, (hidden, indices, weights))
        self.assertIs(hidden, x)
        self.assertIs(weights, scores)
        torch.testing.assert_close(mapped, torch.tensor([[0, 2]]))
        torch.testing.assert_close(indices, torch.tensor([[2, 1]]))
        self.assertEqual(calls, [1])

    def test_execution_guard(self):
        # Exercise the actual exchange, gradient inverse and hook cleanup on a one-rank permutation.
        class Layer(torch.nn.Module):
            local_expert_indices = range(6)

            def __init__(self):
                super().__init__()
                for name in ("gate_up_proj", "down_proj"):
                    self.register_parameter(
                        name, torch.nn.Parameter(torch.arange(6, dtype=torch.bfloat16).expand(64, 6).t().contiguous())
                    )

            def forward(self, _hidden, indices, weights):
                return self.down_proj.index_select(0, indices.flatten()) * weights.flatten()[:, None]

        layer = Layer()
        plan = SimpleNamespace(
            dispatcher="chunkmoe",
            moe_num_chunks=8,
            chunk_moe_recompute=True,
            fixed_router=False,
            enable_ep_balance=False,
        )
        engine = SimpleNamespace(
            module=SimpleNamespace(named_modules=lambda: [("0.ffn.experts", layer)]),
            fsdp_turbo_config=SimpleNamespace(distributed=SimpleNamespace(ep_plan=plan)),
            engine_config=SimpleNamespace(forward_only=False, offload_policy=False),
        )

        def matrices(m, gradients, partition):
            for p in (m.gate_up_proj, m.down_proj):
                yield p.grad if gradients else p.detach()

        def copy(dst, src, **kwargs):
            dst.copy_(src)

        fake = SimpleNamespace(
            get_world_size=lambda: 1,
            get_rank=lambda g: 0,
            get_global_rank=lambda g, r: 0,
            broadcast=lambda *a, **kw: None,
            all_reduce=lambda *a, **kw: None,
            ReduceOp=ep.dist.ReduceOp,
            all_gather_into_tensor=copy,
            all_to_all_single=copy,
        )
        local = np.array([[5, 2, 4, 0, 3, 1]])
        overrides = dict(
            dist=fake,
            LAYERS=1,
            EXPERTS=6,
            _ep_group=lambda _p, _partition: 0,
            read_layout=lambda _: local,
            _matrices=matrices,
        )
        inputs = (None, torch.tensor([[2, 5]]), torch.ones(1, 2))
        baseline = layer(*inputs)
        with (
            patch.dict(ep.transfer_plan.__globals__, overrides),
            patch.object(torch, "npu", SimpleNamespace(synchronize=lambda _: None), create=True),
        ):
            for forward_only in (True, False):
                with ep.placed_experts(engine, "", forward_only):
                    torch.testing.assert_close(layer(*inputs), baseline)
                    if not forward_only:
                        layer(*inputs)
                        for p in layer.parameters():
                            p.grad = p.detach() * 2
                self.assertFalse(engine._ep_placement_active)
                self.assertFalse(layer._forward_pre_hooks)
                for p in layer.parameters():
                    torch.testing.assert_close(p[:, 0], torch.arange(6, dtype=p.dtype))
                    if not forward_only:
                        torch.testing.assert_close(p.grad, p.detach() * 2)
            with self.assertRaisesRegex(RuntimeError, "test failure"), ep.placed_experts(engine, "", True):
                raise RuntimeError("test failure")
            self.assertTrue(engine._ep_placement_active)
            self.assertFalse(layer._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main()
