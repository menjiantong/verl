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

"""Audit one-turn GRPO groups using integer tensor offsets outside the step timer."""


def dsv41_batch_metrics(batch, prompt_length, response_length, n):
    groups = {}
    bad = 0
    prompts, responses = prompt_length.tolist(), response_length.tolist()
    for key, tag, p, r in zip(batch.keys, batch.tags, prompts, responses, strict=True):
        parts = key.rsplit("_", 2)
        if len(parts) != 3:
            bad += 1
            continue
        uid, sid, idx = parts
        groups.setdefault(uid, set()).add((sid, idx))
        bad += int(
            not (0 < p <= 2048 and 0 < r <= 6144)
            or (p, r, p + r) != (tag.get("prompt_len"), tag.get("response_len"), tag.get("seq_len"))
        )
    expected = {(str(i), "0") for i in range(n)}
    return {
        "audit/rows": len(prompts),
        "audit/padding": sum(bool(t.get("is_padding", False)) for t in batch.tags),
        "audit/bad_lengths": bad,
        "audit/groups": len(groups),
        "audit/complete_groups": sum(sessions == expected for sessions in groups.values()),
        "audit/prompt_tokens": sum(prompts),
        "audit/response_tokens": sum(responses),
    }
