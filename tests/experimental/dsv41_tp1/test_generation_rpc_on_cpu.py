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

"""Use the actual rollout client and server methods with an in-process fake Ray transport."""

import asyncio
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from verl.workers.rollout.dsv41_checked_generation import cached_reply, checked_generate, serve_checked
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput


def params():
    return dict(
        prompt_ids=[1, 15, 4000, 129279],
        sampling_params=dict(temperature=1.0, top_p=1.0, top_k=-1, repetition_penalty=1.0, logprobs=True),
        request_id="turn1",
        session_id="key",
        priority=np.int64(13),
        image_data=None,
        video_data=None,
    )


class Server:
    def __init__(self, mode):
        self.mode = mode
        self.calls = []
        self.pulls = 0
        self.requests = 0
        self.dsv41_generate = SimpleNamespace(remote=self.submit)
        self.dsv41_read_reply = SimpleNamespace(remote=self.pull)

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["priority"] == 13
        assert kwargs["prompt_ids"] == [1, 15, 4000, 129279]
        assert kwargs["sampling_params"] == params()["sampling_params"]
        return TokenOutput(
            token_ids=[1, 129279, 181] * 2048,
            log_probs=[-1.0000123456789, -0.01, -20.3] * 2048,
            stop_reason="length",
            num_preempted=0,
            extra_fields={"global_steps": 1, "num_cached_tokens": 0},
        )

    async def submit(self, request):
        self.requests += 1
        if self.mode == "input" and self.requests == 1:
            request = request[:-1] + bytes([request[-1] ^ 1])
        reply = await serve_checked(self, request)
        if self.mode in ("reply", "permanent"):
            return b"mismatched" + reply
        if self.mode == "pickle":
            raise pickle.UnpicklingError("invalid load key")
        return reply

    async def pull(self, key):
        self.pulls += 1
        return cached_reply(self, key if self.mode != "permanent" else b"")


@pytest.mark.parametrize(
    "mode,submissions,pulls", [("valid", 1, 0), ("reply", 1, 1), ("pickle", 1, 1), ("input", 2, 0)]
)
def test_round_trip(mode, submissions, pulls):
    server = Server(mode)
    doc = params()
    result = asyncio.run(checked_generate(server, doc))
    assert server.calls == [doc] and server.requests == submissions and server.pulls == pulls
    assert result.token_ids == [1, 129279, 181] * 2048
    assert result.log_probs == [-1.0000123456789, -0.01, -20.3] * 2048
    assert result.stop_reason == "length" and result.extra_fields == {"global_steps": 1, "num_cached_tokens": 0}
    assert result.num_preempted == 0


def test_bad_cache_no_resampling():
    server = Server("permanent")
    with pytest.raises(RuntimeError, match="GENERATE_CHECK_FAILED"):
        asyncio.run(checked_generate(server, params()))
    assert len(server.calls) == 1 and server.pulls == 2 and server.requests == 1


def test_live_entrypoints(monkeypatch):
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    monkeypatch.setenv("DSV41_CHECKED_OUTPUT", "1")
    server = Server("valid")

    async def submit(request):
        await vLLMHttpServer.dsv41_generate(server, request)
        return b"fault"

    async def pull(key):
        return await vLLMHttpServer.dsv41_read_reply(server, key)

    server.dsv41_generate.remote = submit
    server.dsv41_read_reply.remote = pull
    client = object.__new__(LLMServerClient)
    client.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(name="vllm", full_determinism=False))
    )
    released = []

    async def acquire(*args, **kwargs):
        return "demo", server

    client._acquire_server = acquire
    client._release_server = lambda *args, **kwargs: released.append((args, kwargs))
    cfg = params()
    cfg.pop("session_id")
    result = asyncio.run(client.generate(**cfg))
    assert len(server.calls) == 1 and server.calls[0]["session_id"] == "turn1"
    assert len(result.token_ids) == 6144 and len(result.log_probs) == 6144
    assert result.extra_fields["min_global_steps"] == result.extra_fields["max_global_steps"] == 1
    assert len(released) == 1 and client._dsv41_checked_generate_seen


def test_full_size_reply_cache():
    from collections import OrderedDict

    from verl.workers.rollout.dsv41_checked_generation import MAX_HISTORY

    assert MAX_HISTORY == 4096
    server = Server("valid")
    server._dsv41_replies = OrderedDict((n.to_bytes(32, "big"), b"ok") for n in range(MAX_HISTORY - 1))
    first = (0).to_bytes(32, "big")
    asyncio.run(checked_generate(server, params()))
    assert cached_reply(server, first) == b"ok"
    asyncio.run(checked_generate(server, dict(params(), request_id="turn2")))
    assert cached_reply(server, first) == b""
    assert len(server._dsv41_replies) == MAX_HISTORY
    assert len(server.calls) == 2


def _dp_server():
    from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

    srv = object.__new__(vLLMHttpServer)
    srv._disaggregation_role = "null"
    srv.config = SimpleNamespace(
        data_parallel_size=128,
        enable_prefix_caching=False,
        full_determinism=False,
        multi_turn=SimpleNamespace(enable=False),
        agent=SimpleNamespace(default_agent_loop="single_turn_agent"),
    )
    return srv


def test_native_dp_preserves_sticky_when_needed(monkeypatch):
    import zlib

    server = _dp_server()
    key = "fixed-turn"
    expected = zlib.crc32(key.encode()) % 128
    monkeypatch.delenv("DSV41_NATIVE_DP_BALANCE", raising=False)
    assert server._dp_rank_for_session(key) == expected
    monkeypatch.setenv("DSV41_NATIVE_DP_BALANCE", "1")
    assert server._dp_rank_for_session(key) is None
    for target, attr, value in [
        (server, "_disaggregation_role", "decode"),
        (server.config, "enable_prefix_caching", True),
        (server.config, "full_determinism", True),
        (server.config.multi_turn, "enable", True),
        (server.config.agent, "default_agent_loop", "other"),
    ]:
        original = getattr(target, attr)
        setattr(target, attr, value)
        assert server._dp_rank_for_session(key) == expected
        setattr(target, attr, original)


def test_native_dp_burst_4096(monkeypatch):
    from collections import Counter

    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    monkeypatch.setenv("DSV41_NATIVE_DP_BALANCE", "1")
    server = _dp_server()
    size = 128
    client = SimpleNamespace(
        reqs_in_flight={}, engine_inflight=Counter(), client_count=1, core_engines=list(range(size)), eng_start_index=0
    )
    for i in range(4096):
        if i % 307 == 0:
            client.lb_engines = [[0, 0, 0.0] for _ in range(size)]
        key = f"id-{i}"
        rank = server._dp_rank_for_session(key)
        req = SimpleNamespace(request_id=key, pooling_params=None, data_parallel_rank=rank)
        assert rank is None
        engine = DPLBAsyncMPClient.get_core_engine_for_request(client, req)
        assert DPLBAsyncMPClient.get_core_engine_for_request(client, req) == engine
    assert len(client.reqs_in_flight) == 4096
    assert len(client.engine_inflight) == size and set(client.engine_inflight.values()) == {32}
