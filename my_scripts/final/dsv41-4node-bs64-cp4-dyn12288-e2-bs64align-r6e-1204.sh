#!/usr/bin/env bash
# =============================================================================
# 唯一任务名：dsv41-4node-bs64-cp4-dyn12288-e2-bs64align-r6e-1204
#
# 目的：E2（CP=4 + packed-TND，bs64 对齐）预算扫描点 r6e：三分支预算 8192→12288。
#   前情 r6d（8192，KV2G+CG128 引擎对齐后）3 步可用：step2 稳态 gen 0.177 ms/token
#   （E3 稳态 0.155-0.211 ✓）、step 1050 µs/token（vs E3R2 836，+26%；含 moechunk4 vs 8、
#   TND 整层重算的混入，UA 674/1422 s 占主导）。按任务 3.2 从 8192 逐步上调 → 本臂 12288。
#   判据：3 步无 OOM（r6d 峰值 42.8/61.27 GiB，余量 ~18 GiB）；UA/step 按 token 归一
#   对比 r6d step2（498 µs/token）与 E3 稳态（~399）。
#   前情：bs64align dyn20480 长跑版（本脚本 r5 血统）step1 update_actor OOM：
#     fsdpturbo_cp_recomp moe.py:304 clamp_swiglu 申请 262 MiB / 仅 177 MiB 空闲
#     （已分配 50.15 / reserved 50.30 / 61.27 GiB，NPU 14）；[1202 TND-CP] split 14 条
#     ⇒ CP 接线正确，死于容量：CP=4 + bs64 + 20480 预算不可行。
#   本臂：唯一改动 = actor/ref/rollout 三键 20480→8192（与 E3 基线一致，单变量）。
#   判据：3 步无 OOM ⇒ CP4 在基线预算下可行（任务 3.2 再从 8192 逐步上调）；
#         仍 OOM ⇒ CP4 在 bs64 上还给不出基线点，需再降（如 6144）或调 KV/CP 细节。
#   注：TRAIN_BSZ=64/CP=4/每 data-rank 32 条/步 与 bs64align 版逐字一致（上版已由 split 行验证接线）。
#   重提说明（r6b）：r6（job 9fcd66d9）01:08 提交后排队 76 分钟，02:21-02:24 之间被平台以
#     code=12 Killed 终止（dur=00:00:00，从未起跑；同时段有占卡作业 devai-glm-copy-7532 生成，
#     疑为排挤）。r6b 内容与 r6 逐字一致（仅任务名/快照目录后缀），重提排队。
#   r6e 说明（12-04 07:36）：r6d 三步探针证明引擎对齐后 CP4 可行（step1 gen 595→steady
#     240 s/1.35M tokens）。r6e = r6d + 三键预算 8192→12288（唯一增量），检验更大
#     micro-batch 是否摊薄 UA（674 s 占 step 47%）。
#   r6d 说明（12-04 06:10）：r6c 已验证 KV 2 GiB 生效（reserved 1.93 GiB、Waiting 0、KV 不饱和），
#     但 gen 仍慢（吞吐 ~10x 低于 E3）——第二处偏离：CP 基座 CUDAGRAPH_CAPTURE_SIZES 上限 32，
#     E3 基线为 128（bs64 每引擎批 128，超 32 走 eager decode）。r6d = r6c + CG 128。
#   r6c 说明（12-04 04:50）：r6b step1 完成（step 4612.33 s、UA 451.44 s −40.5%、max_alloc
#     42.79 GiB 省 3.2 GiB、8192 预算未 OOM），但 **gen 3773.65 s 异常**——日志证实引擎只
#     reserved 1.00 GiB KV（CP 基座默认），而 E3 基线（1128 more.sh :142）为 2 GiB；
#     bs64=512 样本在 1 GiB KV 下排队（Running 56-60 reqs + Waiting），吞吐降到 ~30-90 tok/s。
#     ⇒ r6c = r6b + KV 2 GiB（对齐基线，rollout-only 变量），其余逐字一致。
#
# 环境变量（按规则 1.9：全部在本脚本内设定并说明，不在平台创建时注入）：
#   TRAIN_BSZ=64
#       作用：本臂唯一对齐变量。train_batch_size=64、ppo_mini_batch_size=64
#       ⇒ 每步 64 prompts × rollout.n 8 = 512 条，与基线完全一致。
#   MY_ENV_DSV41_CP_SIZE=4
#       作用：CP 并行度（kv_allgather_parallel_size=4）；>1 时 CP 基座追加
#       actor+ref 的 turbo_config.data.sfa_layout=TND 与 kv_allgather_parallel_size=4。
#   MY_ENV_DSV41_FSDP_TURBO_OVERLAY=/efs_rl/m00899630/workspace/fsdpturbo_cp_recomp
#       作用：合并树 overlay（cf30b14 + ac5da6a worktree 补丁），提供 packed-TND
#       整层重算（TND_RECOMPUTE_PLAN）与 1202 TND-CP pad 修复。
#   MY_ENV_DSV41_TND_RECOMPUTE_PLAN=1
#       作用：整层 recompute plan（CP+TND 下不重算整层放不下激活）。
#   VERL_DSV41_MAX_BATCH_SIZE=32
#       作用：Engram/compressor 状态缓存容量；CP=4 时每 data-rank 32 条/step（本臂即此形状）。
#   MY_ENV_DSV41_RL_TND_DEBUG=1
#       作用：逐 micro-batch 打印 samples=/total= 与 [1202 TND-CP] split 行（并发实测）。
#   MY_ENV_DSV41_STEPS=3
#       作用：3 步探针（找 CP4 在 bs64 的可行预算点；可行后再起长跑）。
#   SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1203_e2_cp4_dyn12288_bs64align_r6e
#       作用：step1 全 64 rank torch_memory 快照目录（独立）。
#   MY_ENV_DSV41_CHUNKED_LOGPROB=1 / MY_ENV_DSV41_HEAD_CAST=per_chunk /
#   MY_ENV_DSV41_HEAD_VOCAB_CHUNK=16384
#       作用：分块 logprob head（与基线同款；[1202] split 对 real CP 硬性要求 CHUNKED_LOGPROB=1）。
#
# 其余与 bs64align 版（dyn20480，step1 UA OOM 已停）逐字一致；相对基线的唯一让步：swap mhc 不开。
# =============================================================================
set -eo pipefail

export TRAIN_BSZ=64
# [r6c] 对齐 E3 基线的 KV 预算：CP 基座默认 1 GiB（r6/r6b 实测引擎只 reserved 1.00 GiB、
# bs64 下 512 样本排队等待、gen 3773.65 s vs E3 同批 ~600 s）；E3 基线（1128 more.sh）为 2 GiB。
# 唯一增量 = MY_ENV_DSV41_KV_CACHE_BYTES（rollout-only，不影响训练显存）。
export MY_ENV_DSV41_KV_CACHE_BYTES=${MY_ENV_DSV41_KV_CACHE_BYTES:-2073741824}
# [r6d] 对齐 E3 基线的 cudagraph 尺寸：CP 基座默认上限 32（cp_base_v1.sh:106），而 E3 基线
# （1128 more.sh:143）扩到 128；按 cudagraph 上限公式 bs64×n8×turns2÷(64/TP8)=128/引擎，
# 超上限的批走 eager decode（r6c 实测 Running ~100 reqs > 32、吞吐仍仅 ~10× 低于 E3）。
# 唯一增量 = MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES（rollout-only）。
export MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES="[1,2,4,8,16,24,32,48,64,80,96,112,128]"
export MY_ENV_DSV41_CP_SIZE=4
export MY_ENV_DSV41_FSDP_TURBO_OVERLAY=/efs_rl/m00899630/workspace/fsdpturbo_cp_recomp
export MY_ENV_DSV41_TND_RECOMPUTE_PLAN=1
export VERL_DSV41_MAX_BATCH_SIZE=32
export MY_ENV_DSV41_RL_TND_DEBUG=1
export MY_ENV_DSV41_STEPS=3
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1203_e2_cp4_dyn12288_bs64align_r6e
export MY_ENV_DSV41_CHUNKED_LOGPROB=1
export MY_ENV_DSV41_HEAD_CAST=per_chunk
export MY_ENV_DSV41_HEAD_VOCAB_CHUNK=16384

exec bash /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl/my_scripts/final/1203_1126_dsv41_4node_dapo17k_yundao_cp_base_v1.sh \
  ++actor_rollout_ref.actor.use_dynamic_bsz=True \
  ++actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 \
  ++actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=12288 \
  ++actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288
