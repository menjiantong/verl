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

"""Geometry shared by colocated DeepSeek V4.1 Flash training and rollout."""

from dataclasses import dataclass

# Checkpoint properties, independent of the number of hosts.
LAYERS = 40
EXPERTS = 384
HIDDEN = 5120
INTERMEDIATE = 2304
ENGRAM_HEADS = 24


@dataclass(frozen=True)
class ExpertPartition:
    world: int
    experts: int = EXPERTS

    def __post_init__(self):
        if self.world < 1 or self.experts < 1 or self.experts % self.world:
            raise ValueError(f"{self.experts} experts cannot be evenly split over {self.world} ranks")

    @property
    def local(self):
        return self.experts // self.world

    def first(self, rank):
        if not 0 <= rank < self.world:
            raise ValueError(f"Unknown EP rank {rank} for world size {self.world}")
        return rank * self.local

    def check_colocation(self, tp, dp, ep):
        if (tp, dp, ep) != (1, self.world, self.world):
            raise ValueError(f"Expected TP1, DP=EP={self.world}")

    @property
    def packed_shapes(self):
        return {
            "w13_weight": (self.local, HIDDEN, 2 * INTERMEDIATE),
            "w2_weight": (self.local, INTERMEDIATE, HIDDEN),
        }
