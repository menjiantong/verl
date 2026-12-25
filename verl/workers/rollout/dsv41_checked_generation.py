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

"""Checked transport for a single text-only generate RPC, with no regeneration.

Send bytes, not a Python object graph, through Ray. A server keeps immutable
replies for one full round (at most 4096 concurrent requests in this sweep).
Each request includes the freshly allocated vLLM request ID. A client seeing
a corrupt response can only ask for those same bytes, never submit it again.
"""

import logging
import math
import pickle
from collections import OrderedDict
from hashlib import sha256

import msgspec
import numpy as np
from ray.exceptions import RaySystemError

from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__name__)
MAX_HISTORY = 4096
REJECTED = b"DSV41_REJECTED_BEFORE_GENERATION"


def _encode_scalar(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Unsupported field on the DSV41 math rollout path: {type(obj)}")


def _pack(obj):
    return msgspec.msgpack.encode(obj, enc_hook=_encode_scalar)


def _digest(key, payload):
    h = sha256(key)
    h.update(payload)
    return h.digest()


async def serve_checked(server, request):
    key, payload = request[:32], request[32:]
    if len(key) != 32 or sha256(payload).digest() != key:
        return REJECTED
    if not hasattr(server, "_dsv41_replies"):
        server._dsv41_replies = OrderedDict()
    cache = server._dsv41_replies
    if key in cache:
        return cache[key]
    params = msgspec.msgpack.decode(payload)
    output = await server.generate(**params)
    if output.log_probs is not None and (
        len(output.log_probs) != len(output.token_ids) or not all(map(math.isfinite, output.log_probs))
    ):
        raise ValueError("DSV41_GENERATE_INVALID sampled log probabilities")
    data = _pack(output.model_dump(mode="python"))
    packet = _digest(key, data) + data
    cache[key] = packet
    while len(cache) > MAX_HISTORY:
        cache.popitem(last=False)
    return packet


def cached_reply(server, key):
    # A missing entry cannot be substituted with a fresh stochastic sample.
    return getattr(server, "_dsv41_replies", {}).get(key, b"")


async def checked_generate(server, params):
    payload = _pack(params)
    key = sha256(payload).digest()
    request = key + payload
    submitted = False
    for attempt in range(1, 4):
        try:
            if submitted:
                reply = await server.dsv41_read_reply.remote(key)
            else:
                submitted = True
                reply = await server.dsv41_generate.remote(request)
                if reply == REJECTED:
                    submitted = False
                    logger.warning("DSV41_GENERATE_INPUT_REJECTED attempt=%d", attempt)
                    continue
        except (RaySystemError, pickle.UnpicklingError) as exc:
            logger.warning("DSV41_GENERATE_READ_FAILED attempt=%d error=%s", attempt, type(exc).__name__)
            continue
        if not isinstance(reply, bytes) or len(reply) <= 32 or _digest(key, reply[32:]) != reply[:32]:
            logger.warning("DSV41_GENERATE_REPLY_MISMATCH attempt=%d", attempt)
            continue
        output = TokenOutput.model_validate(msgspec.msgpack.decode(reply[32:]))
        if attempt > 1:
            logger.warning("DSV41_GENERATE_RECOVERED attempt=%d", attempt)
        return output
    raise RuntimeError("DSV41_GENERATE_CHECK_FAILED after three transfers")
