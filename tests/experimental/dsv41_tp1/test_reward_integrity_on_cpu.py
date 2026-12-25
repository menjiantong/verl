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

"""CPU checks for real DataProto fidelity, bounded retries, no resampling and non-finite rewards."""

import asyncio
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.dsv41_reward_integrity import input_digest, receive_checked, send_checked


def sample():
    ids = torch.tensor([[42, 170, 55, 7]], dtype=torch.long)
    batch = TensorDict(
        dict(
            prompts=ids[:, :2].clone(),
            responses=ids[:, 2:].clone(),
            input_ids=ids,
            position_ids=torch.arange(4).view(1, 4),
            attention_mask=torch.ones_like(ids),
        ),
        batch_size=1,
    )
    return DataProto(
        batch=batch,
        non_tensor_batch=dict(
            data_source=np.array(["dapo_math"]), reward_model=np.array([{"ground_truth": "12"}], dtype=object)
        ),
    )


def test_reward_retry(caplog):
    sent = sample()
    original = input_digest(sent)
    calls, scores = [], []

    async def score(data):
        scores.append(input_digest(data))
        return {"reward_score": np.float32(0.75), "reward_extra_info": {"acc": 1.0}}

    async def rpc(data, digest):
        packet = pickle.loads(pickle.dumps(data))
        calls.append(digest)
        if len(calls) == 1:
            packet.batch["responses"][0, 0] = 2**46
        elif len(calls) == 2:
            packet.non_tensor_batch["reward_model"][0]["ground_truth"] = "33"
        return await receive_checked(score, packet, digest)

    result = asyncio.run(send_checked(rpc, sent, 129280))
    assert result == {"reward_score": 0.75, "reward_extra_info": {"acc": 1.0}}
    assert scores == [original] and calls == [original] * 3 and input_digest(sent) == original


def test_rejected_requests():
    calls = []

    async def reject(data, digest):
        calls.append(digest)
        return None

    with pytest.raises(RuntimeError, match="REQUEST_FAILED"):
        asyncio.run(send_checked(reject, sample(), 129280))
    assert len(calls) == 3
    for invalid in (-1, 129280):
        data = sample()
        data.batch["input_ids"][0, -1] = invalid
        with pytest.raises(ValueError, match="SOURCE_INVALID"):
            asyncio.run(send_checked(reject, data, 129280))
    assert len(calls) == 3


def test_bad_score():
    async def rpc(data, digest):
        return {"reward_score": 1.0}, b"wrong"

    with pytest.raises(RuntimeError, match="REPLY_MISMATCH"):
        asyncio.run(send_checked(rpc, sample(), 129280))

    async def invalid(data):
        return {"reward_score": float("nan")}

    data = sample()
    with pytest.raises(ValueError, match="Non-finite"):
        asyncio.run(receive_checked(invalid, data, input_digest(data)))


def test_real_agent_reward_path(monkeypatch):
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
    from verl.experimental.reward_loop.reward_loop import RewardLoopWorker

    monkeypatch.setenv("DSV41_CHECKED_OUTPUT", "1")
    worker = object.__new__(RewardLoopWorker)
    agent = object.__new__(AgentLoopWorker)
    agent.model_config = SimpleNamespace(hf_config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=129280)))
    agent.processor = None
    agent._compute_multi_modal_inputs = lambda *args: {}
    agent._get_mm_processor_kwargs = lambda *args: {}
    calls = []

    async def real_score(data):
        calls.append(data.batch["responses"].tolist())
        return {"reward_score": 1.0, "reward_extra_info": {"acc": 1}}

    worker.compute_score = real_score

    async def rpc(data, digest):
        packet = pickle.loads(pickle.dumps(data))
        return await worker.compute_score_checked(packet, digest)

    handle = SimpleNamespace(compute_score_checked=SimpleNamespace(remote=rpc))
    agent.reward_loop_worker_handles = [handle]
    output = SimpleNamespace(
        prompt_ids=[42, 170],
        response_ids=[55, 7],
        reward_score=None,
        mm_processor_kwargs={},
        multi_modal_data=None,
        num_turns=1,
        extra_fields={},
        metrics=SimpleNamespace(),
    )
    asyncio.run(agent._compute_score([output], dict(data_source="dapo_math", reward_model={"ground_truth": "12"})))
    assert output.reward_score == 1.0 and output.extra_fields["reward_extra_info"]["acc"] == 1
    assert calls == [[[55, 7]]] and agent._checked_reward_seen
