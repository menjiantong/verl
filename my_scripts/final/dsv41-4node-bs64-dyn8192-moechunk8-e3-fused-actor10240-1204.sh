#!/usr/bin/env bash
# =============================================================================
# 唯一任务名：dsv41-4node-bs64-dyn8192-moechunk8-e3-fused-actor10240-1204
#
# 目的（用户 12-04 12:2x 指令）：**E3 预期最优组合验证臂** = E3 基座（chunkmoe=8 + 6 个
#   dynamic 键，bs64/512 样本/步）+ 融合算子三件套（clipped_swiglu + triton_inplace_rope +
#   mhc_post ascendc）+ actor 训练预算 8k→10,240（rollout/ref 保持 8192）。
#
# 组合依据（实验记录 58/61-62 行，均为 3 步云道 e2e 已通过臂）：
#   1) E3-fusedops（03:19 通过，判据①-⑤全绿）：ref/olp 前向大幅加速（同受融合算子影响）、
#      UA −6.2%、整体 −8.7%/token；max_alloc 45.09 GiB；回退告警 0 条；
#      step2 1076.54 s / 1,385,185 tok = 777.2 µs/token；step3 934.37 s / 1,305,491 = 715.7。
#   2) E3-actor10k（03:35 通过，无 OOM）：稳态 UA 336.4/336.1 µs/token（vs 8k 全轨迹最低
#      358.9 = −6.3%）；max_alloc 45.73-45.75 GiB；actor 12k 在高水位步 OOM（52.96 GiB 墙）
#      ⇒ actor 轴最优点 = 10,240。
#   预期：两收益叠加，显存 ~45.7-45.9 GiB（融合省内存 vs 10k 增激活，二者量级相近）。
#
# 判据：① 3 步无 OOM；② 无 "ops.mhc_post='ascendc' is unavailable" 回退告警（出现即回退 eager）；
#      ③ 无 clipped_swiglu/rope JIT 报错、无 aclnn/EZ 错误；④ step2/3 按 token vs E3-fusedops
#      （777.2 / 715.7 µs/token）与 E3-actor10k（747.0 / 800.6）应不劣化，UA 段为目标收益；
#      ⑤ 数值：entropy/pearson/KL 与 E3 同量级。
#   ※ 本臂 3 步（探针口径）；通过后如要长跑 100 步，由用户指示另提（STEPS=100 + 新快照目录）。
#   ※ 未纳入：lightning_indexer（custom_li 未装/li 线未彻底验证）、compressor（910_93 缺 grad
#      kernel）、premix（镜像无符号）——按任务 3.1 "未彻底验证不上"口径。
#
# 环境变量（按规则 1.9：全部在本脚本内设定并说明，不在平台创建时注入）：
#   MOE_NUM_CHUNKS=8
#       作用：E3 唯一变量（基线 4 → 8），降每 chunk MoE 激活峰值（bs64 可行性关键）。
#   MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1
#       作用：融合算子①——cann_ops_nn.clipped_swiglu(+grad)，镜像内置（单 die fwd mean_rel
#       1.4e-3、bwd gnorm 8533.86 vs 8534.02；swiglu_limit=10.0>0）。
#   MY_ENV_TRAIN_TRITON_INPLACE_ROPE=1
#       作用：融合算子②——layers.py device_type cpu→npu（npu_rotary_mul 写回；单 die fwd/bwd
#       逐位一致 max_abs=0，fwd+bwd 3.0×）。
#   MY_ENV_DSV41_OPS_BACKEND='{"mhc_post":"ascendc"}'
#       作用：融合算子③——内置 cann_ops_transformer mhc_post/backward（云道树已打两算子补丁；
#       单 die 微基准 fwd+bwd S=2416 16.92→1.57 ms，10.8×）。
#   MY_ENV_DSV41_RL_TND_DEBUG=1
#       作用：逐 micro-batch 打印 [1120 RL TND] samples=/total=（并发实测）。
#   MY_ENV_DSV41_STEPS=3
#       作用：3 步探针（step1 含首次 JIT 编译不作性能；取 step2/3 对比）。
#   VERL_DSV41_MAX_BATCH_SIZE=8
#       作用：Engram/compressor 状态缓存容量（E1/E3 同款）。
#   SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1204_e3_fused_actor10240_moechunk8_dyn8192_bs64
#       作用：step1 全 64 rank torch_memory 快照目录（独立）。
#   EXPERIMENT_NAME
#       作用：日志/实验标识（默认 DSV41-4node-bs64-e3-fused-actor10240-1204）。
#
# 基座 = E3 脚本（1128 more.sh + MOE_NUM_CHUNKS=8 + 6 个 dynamic 键）；本臂增量 =
#   3 个融合开关（与 E3-fusedops 逐字一致）+ actor 键 8192→10240（与 E3-actor10k 同款）。
#   运行条件与基线一致（不带 skip_mm_profiling / HCCL 覆盖 / 侧车）。
# =============================================================================
set -eo pipefail

export MOE_NUM_CHUNKS=8
export MY_ENV_DSV41_RL_TND_DEBUG=1
export MY_ENV_DSV41_STEPS=3
export VERL_DSV41_MAX_BATCH_SIZE=8
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1204_e3_fused_actor10240_moechunk8_dyn8192_bs64
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-DSV41-4node-bs64-e3-fused-actor10240-1204}

# ---- 融合算子三件套（与 E3-fusedops 逐字一致）----
export MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=1
export MY_ENV_DSV41_OPS_BACKEND='{"mhc_post":"ascendc"}'

# ---- 静态守卫（缺落点就早退，避免静默无效）----
R=/efs_rl/m00899630/workspace/dsv41-verl-refactor
V=$R/verl/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py
grep -q 'MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU' "$V" 2>/dev/null || {
  echo "ERROR: fsdp_turbo_dsv41_impl.py 缺 clipped_swiglu 开关" >&2; exit 21; }
grep -q 'MY_ENV_TRAIN_TRITON_INPLACE_ROPE' "$V" 2>/dev/null || {
  echo "ERROR: fsdp_turbo_dsv41_impl.py 缺 rope 开关" >&2; exit 22; }
grep -q '_get_mhc_post_ops' "$R/FSDPTurbo/fsdp_turbo/ops/mhc/mhc_ascendc.py" 2>/dev/null || {
  echo "ERROR: mhc_ascendc.py 缺两算子补丁（mhc_post 会静默回退 eager）" >&2; exit 23; }

echo "MY_DEBUG_LOG [1204 e3-fused-actor10240] swiglu=1 rope=1 ops=$MY_ENV_DSV41_OPS_BACKEND moechunk=8 dyn=actor10240/ref8192/roll8192 steps=$MY_ENV_DSV41_STEPS bsz=64" >&2

exec bash /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl/my_scripts/final/1128_1126_dsv41_4node_dapo17k_yundao_engrambuf_v2_64_graph128_more.sh \
  ++actor_rollout_ref.actor.use_dynamic_bsz=True \
  ++actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
  ++actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
  ++actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
