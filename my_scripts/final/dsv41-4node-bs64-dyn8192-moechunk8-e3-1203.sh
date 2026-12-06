#!/usr/bin/env bash
# =============================================================================
# 唯一任务名：dsv41-4node-bs64-dyn8192-moechunk8-e3-1203
#
# 目的：以 E1（基线 + dynamic bsz 8192）为基，**唯一变量 = 放大 chunk moe**：
#   ep_plan.moe_num_chunks 4 → 8（chunk 数加倍 ⇒ 每 chunk 的 MoE 激活峰值减半，
#   目标降低 update_actor 阶段显存）。其余与 E1 逐字一致。
#   依据：1126 基座 :178/:315（MOE_NUM_CHUNKS → ep_plan.moe_num_chunks）；
#   chunk_moe_recompute 保持 true 不动（那是另一个变量）。
#
# 环境变量（按规则 1.9：全部在本脚本内设定并说明，不在平台创建时注入）：
#   MOE_NUM_CHUNKS=8
#       作用：本臂唯一变量。MoE 计算按 8 个 chunk 串行（基线为 4），降低每 chunk
#       的临时激活与权重 cast 峰值 ⇒ 目标降显存；代价是 chunk 内并行度下降。
#   MY_ENV_DSV41_RL_TND_DEBUG=1
#       作用：逐 micro-batch 打印 [1120 RL TND] samples=/total=（与 E1 同口径）。
#   MY_ENV_DSV41_STEPS=3
#       作用：只跑 3 步（step1 warmup，取 step2/3 与 E1/基线对比）。
#   VERL_DSV41_MAX_BATCH_SIZE=8
#       作用：Engram/compressor 状态缓存容量 >= 单包最大样本数（E1 同款）。
#   SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1203_e3_moechunk8_dyn8192_bs64
#       作用：step1 全 64 rank torch_memory 快照目录（独立，便于与 E1 峰值对比）。
#
# 运行条件与基线一致：不带 skip_mm_profiling、不带 HCCL 端口覆盖、不带侧车。
# =============================================================================
set -eo pipefail

export MOE_NUM_CHUNKS=8
export MY_ENV_DSV41_RL_TND_DEBUG=1
export MY_ENV_DSV41_STEPS=3
export VERL_DSV41_MAX_BATCH_SIZE=8
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1203_e3_moechunk8_dyn8192_bs64

exec bash /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl/my_scripts/final/1128_1126_dsv41_4node_dapo17k_yundao_engrambuf_v2_64_graph128_more.sh \
  ++actor_rollout_ref.actor.use_dynamic_bsz=True \
  ++actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
  ++actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
  ++actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
