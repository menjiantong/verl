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

"""Resolve the real TP1 entry point on CPU. Only 'run' may attach to an existing cluster."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_cluster(nodes, devices):
    import ray

    ray.init(address=os.environ["RAY_ADDRESS"], log_to_driver=False)
    try:
        hosts = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("NPU", 0)]
        require(len(hosts) == nodes, f"Expected {nodes} Ray NPU hosts, got {len(hosts)}")
        require(len({n["NodeManagerAddress"] for n in hosts}) == nodes, "Duplicate Ray host addresses")
        require(all(n["Resources"]["NPU"] == devices for n in hosts), "Unexpected NPU count per host")
        require(ray.available_resources().get("NPU", 0) >= nodes * devices, "Insufficient free Ray NPU resources")
    finally:
        ray.shutdown()


def verify(cfg):
    import torch
    from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import get_mixprecision_policy
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
    from fsdp_turbo.memory.swap_optimizer import AdamWSwap
    from fsdp_turbo.utils.dtype import get_dtype

    from verl.utils.dsv41_topology import ENGRAM_HEADS, EXPERTS, HIDDEN, INTERMEDIATE, LAYERS, ExpertPartition

    nodes, devices = cfg.trainer.nnodes, cfg.trainer.n_gpus_per_node
    world = nodes * devices
    partition = ExpertPartition(world)
    group = cfg.actor_rollout_ref
    actor, ref, roll = group.actor, group.ref, group.rollout
    partition.check_colocation(roll.tensor_model_parallel_size, roll.data_parallel_size, roll.expert_parallel_size)
    require(roll.n_gpus_per_node == devices, "Rollout devices per node differ from the trainer")
    require(roll.pipeline_model_parallel_size == 1, "PP is incompatible with local export")
    require(
        cfg.trainer.v1.trainer_mode == "colocate_async"
        and cfg.trainer.v1.colocate_async.watermark_batches == 1
        and cfg.trainer.total_training_steps == 3,
        "Expected colocate_async with 1 watermark batch and 3 steps",
    )
    require(
        actor.use_kl_loss and not actor.fsdp_config.forward_only and ref.fsdp_config.forward_only,
        "Expected training Actor and frozen Ref",
    )
    require(actor.ppo_epochs == 1 and actor.ppo_mini_batch_size == cfg.data.train_batch_size, "PPO update size")
    require(
        actor.optim.optimizer_impl == "fsdp_turbo.memory.swap_optimizer"
        and actor.optim.optimizer == AdamWSwap.__name__
        and not actor.fsdp_config.offload_policy,
        "Expected FSDPTurbo AdamWSwap",
    )
    require(cfg.trainer.save_freq == -1 and cfg.trainer.resume_mode == "disable", "No checkpoints with AdamWSwap")
    require(roll.checkpoint_engine.backend == "naive" and roll.dtype == "bfloat16", "Expected BF16 full sync")
    require(not roll.mtp.enable and not roll.mtp.enable_rollout and not roll.ignore_eos, "Expected natural EOS, no MTP")
    require(roll.max_num_batched_tokens == 3072 and roll.max_num_seqs == 256, "Rollout token and sequence caps")
    require(roll.engine_kwargs.vllm.kv_cache_memory_bytes == 2**31, "Expected 2 GiB KV cache")
    require(
        list(roll.cudagraph_capture_sizes) == [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48]
        and roll.engine_kwargs.vllm.async_scheduling,
        "Graph/scheduler",
    )
    require(
        actor.ppo_max_token_len_per_gpu
        == ref.log_prob_max_token_len_per_gpu
        == roll.log_prob_max_token_len_per_gpu
        == 8192,
        "Expected dynamic 8192-token budgets",
    )
    gbs = cfg.data.train_batch_size * roll.n
    require(gbs == int(os.environ["GBS"]) and gbs % world == 0 and roll.n == 8, "Unexpected GBS")
    require(roll.ray_actor_max_concurrency >= gbs, "Ray concurrency below GBS")
    require(roll.max_model_len == cfg.data.max_prompt_length + cfg.data.max_response_length == 8192, "Length mismatch")
    require(not cfg.data.shuffle, "Expected identical input ordering")
    rows = pq.ParquetFile(cfg.data.train_files).metadata.num_rows
    require(rows >= cfg.data.train_batch_size * 3, "Need three batches")
    config = json.loads((Path(group.model.path) / "config.json").read_text())
    text = config.get("text_config", config)
    require(
        (text["n_routed_experts"], text["num_hidden_layers"], text["hidden_size"], text["moe_intermediate_size"])
        == (EXPERTS, LAYERS, HIDDEN, INTERMEDIATE),
        "Unexpected DSV4.1 Flash geometry",
    )
    heads = text["engram_n_heads"] * (text["engram_max_ngram_size"] - 1)
    edp = math.gcd(heads, devices)
    require(heads == ENGRAM_HEADS and edp > 1, "Expected a node-local Engram head partition")
    require(len(text["engram_layer_ids"]) == 2, "Unknown Engram layout")
    if os.getenv("TOKENIZER_PATH"):
        require((Path(group.model.tokenizer_path) / "tokenizer.json").is_file(), "Missing tokenizer")
    env = cfg.ray_kwargs.ray_init.runtime_env.env_vars
    for name in ("VERL_DSV41_TP1", "VERL_DSV41_LOCAL_EXPERT_EXPORT", "FSDP_TURBO_ENGRAM_SHARE_MODEL"):
        require(env.get(name) == "1", f"Missing Ray setting {name}")
    require(env.get("FSDP_TURBO_SWAP_HOST_PINNED") == "0", "Expected pageable optimizer states")
    require(cfg.trainer.v1.colocate_async.carry_groups == 48, "Expected 48 extra prompt groups")
    require(not env.get("DSV41_TRAIN_HOT1"), "Legacy BF16/EP64 hot expert path is not supported")
    require(
        env.get("DSV41_NATIVE_DP_BALANCE") == "1"
        and not roll.enable_prefix_caching
        and not roll.multi_turn.enable
        and not roll.full_determinism
        and roll.agent.default_agent_loop == "single_turn_agent",
        "Single-turn DP routing",
    )
    numa = env.get("VERL_DSV41_NUMA_NODES")
    if numa and numa != "auto":
        ids = [int(x) for x in numa.split(",")]
        require(len(ids) == devices and min(ids) >= 0, "One NUMA ID per local rank is required")
    cache = int(env.get("VERL_DSV41_REF_CACHE_LAYERS", "0"))
    require(0 <= cache <= LAYERS, "Bad Ref cache layer count")
    path = env.get("VERL_DSV41_EP_LAYOUT")
    if path:
        placement = np.asarray(json.loads(Path(path).read_text()))
        require(
            placement.dtype.kind in "iu"
            and placement.shape == (LAYERS, EXPERTS)
            and np.all(np.sort(placement, axis=1) == np.arange(EXPERTS)),
            "Invalid placement permutation",
        )
    master = os.environ["ACTOR_MASTER_DTYPE"]
    for role, expected in ((actor, master), (ref, "bf16")):
        require(role.strategy == "fsdp_turbo_dsv41" and role.fsdp_config.model_dtype == expected, "Master dtype")
        # Use the same class and conversion path as FSDPTurboEngine._init_turbo_config.
        turbo = _dict_to_dataclass(FSDPTurboConfig, OmegaConf.to_container(role.fsdp_config.turbo_config, resolve=True))
        plan = turbo.distributed
        mesh = (
            plan.fully_shard_parallel_size,
            plan.expert_parallel_size,
            plan.expert_fully_shard_parallel_size,
            plan.tensor_parallel_size,
            plan.kv_allgather_parallel_size,
        )
        require(mesh == (world, world, 1, 1, 1), f"Mesh mismatch {mesh}")
        require(turbo.model.torch_dtype is get_dtype(expected), "Wrong model initialization dtype")
        mixed = get_mixprecision_policy(plan.fsdp_plan)
        require(mixed.param_dtype is torch.bfloat16, "Expected BF16 parameter compute")
        require(mixed.reduce_dtype is torch.float32, "Expected FP32 reductions")
        require(turbo.model.engram_storage_backend == "host_offload", "Unexpected Engram storage")
    print(
        f"OK nodes={nodes} x {devices} TP1 DP=EP=FSDP={world} experts/rank={partition.local} "
        f"EDP={edp} readers/shard={devices // edp} GBS={cfg.data.train_batch_size}x{roll.n}={gbs} "
        f"responses/rank={gbs // world} master={master} reduce=fp32 compute=bf16 Ref/rollout=bf16 "
        f"layout={'on' if path else 'off'} ref_cache={cache} NUMA={numa or 'off'}",
        flush=True,
    )


def main():
    mode, *overrides = sys.argv[1:]
    require(mode in ("check", "run"), "Choose check or run")
    if mode == "check" and os.getenv("ASCEND_HOME_PATH"):
        # Keep the actual Ray worker path in the config, but skip CANN's JIT op
        # registration in this offline Python process.
        cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
        sys.path[:] = [p for p in sys.path if not Path(p).resolve().is_relative_to(cann)]
    base = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(base / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)
        OmegaConf.resolve(cfg)
    verify(cfg)
    output = os.getenv("TP1_CONFIG_OUT")
    if output:
        with Path(output).open("x", encoding="utf-8") as f:
            OmegaConf.save(cfg, f, resolve=True)
    if mode == "run":
        verify_cluster(cfg.trainer.nnodes, cfg.trainer.n_gpus_per_node)
        os.execv(sys.executable, [sys.executable, "-m", "verl.trainer.main_ppo", *overrides])


if __name__ == "__main__":
    main()
