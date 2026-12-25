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

"""Integrity checks for the DSV4.1 math reward RPC between Ray workers."""

import hashlib
import logging
import math

logger = logging.getLogger(__name__)


def input_digest(data):
    h = hashlib.sha256()
    for key in ("prompts", "responses", "input_ids", "attention_mask", "position_ids"):
        tensor = data.batch[key].detach().cpu().contiguous().numpy()
        h.update(repr((key, tensor.shape, tensor.dtype.str)).encode())
        h.update(memoryview(tensor).cast("B") if tensor.size else b"")
    meta = data.non_tensor_batch
    h.update(repr((str(meta["data_source"][-1]), str(meta["reward_model"][-1]["ground_truth"]))).encode())
    return h.digest()


def score_digest(expected, result):
    score = float(result["reward_score"])
    if not math.isfinite(score):
        raise ValueError("Non-finite DSV41 reward")
    return hashlib.sha256(expected + score.hex().encode()).digest()


async def receive_checked(compute, data, expected):
    if input_digest(data) != expected:
        # A rejected request has not been scored. Only this case is retried.
        return None
    result = await compute(data)
    return result, score_digest(expected, result)


async def send_checked(remote, data, vocab_size):
    ids = data.batch["input_ids"]
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= vocab_size):
        raise ValueError("DSV41_REWARD_SOURCE_INVALID token ID outside model vocabulary before reward RPC")
    expected = input_digest(data)
    for attempt in range(1, 4):
        if attempt > 1 and input_digest(data) != expected:
            raise RuntimeError("DSV41_REWARD_SOURCE_CHANGED after rejected RPC")
        reply = await remote(data, expected)
        if reply is None:
            logger.warning("DSV41_REWARD_REQUEST_MISMATCH attempt=%d", attempt)
            continue
        result, digest = reply
        if score_digest(expected, result) != digest:
            raise RuntimeError("DSV41_REWARD_REPLY_MISMATCH")
        if attempt > 1:
            logger.warning("DSV41_REWARD_REQUEST_RECOVERED attempt=%d", attempt)
        return result
    raise RuntimeError("DSV41_REWARD_REQUEST_FAILED after 3 attempts")
