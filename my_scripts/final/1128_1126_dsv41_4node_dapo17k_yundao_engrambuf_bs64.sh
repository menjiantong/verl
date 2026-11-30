#!/usr/bin/env bash
# =============================================================================
# [1128 云道 双特性臂 v2] DSV4.1 4机×16卡 DAPO-17k
#   基线 1126 逐字不动，**只多两个特性**：
#     (1) chunk logits   —— 分块 log-prob/entropy head，不 materialize 稠密 logits
#     (2) swap mhc       —— 整层重算的 checkpoint 边界输入（mHC 残差）换出到主机
#
#   基底: 1126_dsv41_4node_dapo17k_yundao_opt_snapshot_v1.sh
#         （4机 colocate_async + TND + CP=1 + chunkmoe + mhc tile128/f32复用 +
#          整层重算 + Swiglu + 全 rank 快照）
#
# ★ 说明：文件名里的 "engrambuf" 是历史前缀（该臂最初还带 engram 锁页复用），
#   按要求已把除下面两项以外的特性**全部撤回**。文件名保留是为避免出现两份近似
#   脚本造成误跑；**内容以本文件头为准**。
#
# ★ 本脚本不改基底任何超参、形状、拓扑；与 1126 构成单变量 A/B。
#
# -----------------------------------------------------------------------------
# (1) chunk logits —— 三条 export 缺一不可
#     MY_ENV_DSV41_CHUNKED_LOGPROB=1        开启分块路径（不 materialize 稠密 logits）
#     MY_ENV_DSV41_HEAD_CAST=per_chunk      bf16->fp32 的 cast 逐 chunk 做
#     MY_ENV_DSV41_HEAD_VOCAB_CHUNK=16384   权重 cast 按 vocab 行分片
#     （MY_ENV_DSV41_CHUNKED_LOGPROB_SIZE=512 可调）
#
#   ★ 真正降峰值的是后两条：只开 CHUNKED_LOGPROB 只拿到「不 materialize 稠密
#     [B,S,129280] fp32 logits（S=6144 时 3.1 GiB）」，拿不到 head 侧的瞬态优化。
#     三条一起才是完整那一档（苏州实测：峰值 14.82 → 8.65 GiB 来自 per_chunk，
#     权重 cast 瞬态 2.466 → 0.31 GiB 来自 vocab_chunk）。
#
#   跨 5 个文件，缺一环就静默无效 ⇒ 打开时强校验，缺任何一处 exit 9..13：
#     fsdp_turbo/memory/chunk_loss/chunked_logprob.py       实现（新文件）
#     fsdp_turbo/models/deepseek/deepseek_v41/layers.py     ParallelHead 分块分支
#     fsdp_turbo/models/deepseek/deepseek_v41/adapter.py    logprob_targets 透传
#     verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py     supports_chunked_logprob=True
#     verl/workers/engine/fsdp/transformer_impl.py          塞 logprob_targets + 装配输出
#
#   代码自带的约束（会直接 raise，不是建议）：
#     - 不支持 calculate_sum_pi_squared
#     - 不支持 top-K 蒸馏（distillation_use_topk / distillation_only）
#     - 不能与 use_fused_kernels 同开
#     - CP 分片时必须 MY_ENV_DSV41_CP_GATHER_OUTPUT=1（本臂 CP=1，天然满足）
#
# (2) swap mhc
#     MY_ENV_DSV41_SWAP_BLOCK_INPUT=1
#
#   把整层 checkpoint 的边界输入（Block 的位置参数 h，即 mHC 残差 [1,S,HC,D] bf16）
#   通过 ActStash 换出到主机 swap cache，反向重算前再换回。纯 storage 拷贝，
#   **逐位等价**。作用点：fsdp_turbo_config.py:1442-1448 把 recompute_plan 包成
#   RecomputePlanConfig(swap_inputs=True)；消费侧 fsdp_turbo.py:285 用
#   ActStashHooks + _get_swap_manager().get_cache("act_stash")。
#   云道树本来就有这套（含 tests/unit_tests/memory/test_act_stash.py），无需改代码。
#
#   ★ 与基线的兼容性（已核对）：swap_inputs=True 会让 recompute_modules 收到
#     reject_nested=True，而 reject_nested 只校验**重算计划模式**里有无祖先/后代
#     重叠（recompute.py:200 _check_no_nested_checkpoints）。基线计划是单层
#     ["model.layers.{*}"]、40 个兄弟层，不触发；chunkmoe 的内层 checkpoint 走
#     MoE dispatcher，不在这个校验范围内。
#
# -----------------------------------------------------------------------------
# 已**撤回**（曾同步过，按要求移除；云道树已 git checkout 回原状）
#   × engram fetch 训练侧 pinned staging 复用（host_offload_engram.py）
#   × vLLM 输出侧 D2H 同步（outputs.py / gpu_model_runner.py）
#   × swap_plan.pin_memory=false
#   × cudagraph 尺寸扩到 128、clamp_swiglu 原位化
#   × dispatcher / indexer / mhc_ascendc / moe / torch_utils / token_dispatcher 各补丁
#
# 未同步（纯诊断，非训练特性）
#   × vllm-ascend worker.py 的 [1124] 推理内存快照采集
#
# -----------------------------------------------------------------------------
# 用法（与基底完全一致，由 ModelArts 按 rank 拉起）：
#   bash my_scripts/final/1128_1126_dsv41_4node_dapo17k_yundao_engrambuf_v2.sh
#   冒烟：MY_ENV_DSV41_STEPS=3 bash ...
#   只跑其中一项做单变量：
#     MY_ENV_DSV41_ARM_SWAP_MHC=0  bash ...     # 只留 chunk logits
#     MY_ENV_DSV41_ARM_CHUNK_LOGITS=0 bash ...  # 只留 swap mhc
# 状态：已部署，未运行（2026-11-28）。首次跑通后在此补日志路径与步时。
# =============================================================================
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

R=/efs_rl/m00899630/workspace/dsv41-verl-refactor
D=$R/FSDPTurbo/fsdp_turbo
V=$R/verl/verl/workers/engine/fsdp

# ============================ (1) chunk logits ==============================
if [ "${MY_ENV_DSV41_ARM_CHUNK_LOGITS:-1}" = "1" ]; then
  [ -f "$D/memory/chunk_loss/chunked_logprob.py" ] || {
    echo "ERROR: 缺 fsdp_turbo/memory/chunk_loss/chunked_logprob.py（chunk logits 实现未同步）" >&2; exit 9; }
  grep -q 'chunked_logprob_entropy' "$D/models/deepseek/deepseek_v41/layers.py" 2>/dev/null || {
    echo "ERROR: layers.py 缺 ParallelHead 分块分支" >&2; exit 10; }
  grep -q 'logprob_targets' "$D/models/deepseek/deepseek_v41/adapter.py" 2>/dev/null || {
    echo "ERROR: adapter.py 缺 logprob_targets 透传" >&2; exit 11; }
  grep -q 'supports_chunked_logprob' "$V/fsdp_turbo_dsv41_impl.py" 2>/dev/null || {
    echo "ERROR: fsdp_turbo_dsv41_impl.py 缺 supports_chunked_logprob=True" >&2; exit 12; }
  grep -q 'MY_ENV_DSV41_CHUNKED_LOGPROB' "$V/transformer_impl.py" 2>/dev/null || {
    echo "ERROR: transformer_impl.py 缺 chunked logprob 分支" >&2; exit 13; }
  # 下面两个是「真正降峰值」的那一档，必须也在位，否则只拿到一半收益。
  grep -q 'MY_ENV_DSV41_HEAD_CAST' "$D/models/deepseek/deepseek_v41/layers.py" 2>/dev/null || {
    echo "ERROR: layers.py 缺 MY_ENV_DSV41_HEAD_CAST（per_chunk cast 不可用）" >&2; exit 16; }
  grep -q 'MY_ENV_DSV41_HEAD_VOCAB_CHUNK' "$D/memory/chunk_loss/chunked_logprob.py" 2>/dev/null || {
    echo "ERROR: chunked_logprob.py 缺 MY_ENV_DSV41_HEAD_VOCAB_CHUNK（vocab 分片不可用）" >&2; exit 17; }

  export MY_ENV_DSV41_CHUNKED_LOGPROB=1
  export MY_ENV_DSV41_CHUNKED_LOGPROB_SIZE=${MY_ENV_DSV41_CHUNKED_LOGPROB_SIZE:-512}
  # ★ 真正降峰值的是下面两条，只开 CHUNKED_LOGPROB 只拿到「不 materialize 稠密 logits」，
  #   拿不到 head 侧的 cast / 权重 cast 瞬态优化：
  #   HEAD_CAST=per_chunk    ：bf16->fp32 的 cast 从「每 forward 一次整块 [vocab,dim]」
  #                            改成「_project_chunk 里逐 chunk 做」。峰值 14.82 -> 8.65 GiB，
  #                            最大单次分配 4.93 -> 3.70 GiB（苏州单卡实测）。
  #                            head 权重梯度累加 dtype 由 fp32 变 bf16（max|d|=1.5e-5，
  #                            本就以 bf16 存参数）；log_probs/entropy 与 hidden 梯度逐位一致。
  #   HEAD_VOCAB_CHUNK=16384 ：权重 cast 按 vocab 行分片，瞬态 2.466 -> 0.31 GiB。
  #                            每个输出元素仍在完整 hidden 维上做点积，数学恒等。
  #   证据：task/1124_batch_size_64_suzhou/scripts/check_head_dtype_numerics_v2.py
  #         task/1124_batch_size_64_suzhou/scripts/check_head_vocab_chunk_numerics_v1.py
  export MY_ENV_DSV41_HEAD_CAST=${MY_ENV_DSV41_HEAD_CAST:-per_chunk}
  export MY_ENV_DSV41_HEAD_VOCAB_CHUNK=${MY_ENV_DSV41_HEAD_VOCAB_CHUNK:-16384}
  echo "MY_DEBUG_LOG [1128 yundao] chunk_logits ON size=$MY_ENV_DSV41_CHUNKED_LOGPROB_SIZE head_cast=$MY_ENV_DSV41_HEAD_CAST vocab_chunk=$MY_ENV_DSV41_HEAD_VOCAB_CHUNK" >&2
else
  echo "MY_DEBUG_LOG [1128 yundao] chunk_logits OFF" >&2
fi

# ============================== (2) swap mhc ================================
if [ "${MY_ENV_DSV41_ARM_SWAP_MHC:-1}" = "1" ]; then
  # 配置侧开关（云道树自带）；消费侧 ActStash 也在位，这里只做一次存在性校验。
  grep -q 'MY_ENV_DSV41_SWAP_BLOCK_INPUT' "$D/fsdp_turbo_config.py" 2>/dev/null || {
    echo "ERROR: fsdp_turbo_config.py 缺 MY_ENV_DSV41_SWAP_BLOCK_INPUT 开关" >&2; exit 14; }
  grep -q 'ActStashHooks' "$D/fsdp_turbo.py" 2>/dev/null || {
    echo "ERROR: fsdp_turbo.py 缺 ActStashHooks（swap mhc 消费侧）" >&2; exit 15; }

  export MY_ENV_DSV41_SWAP_BLOCK_INPUT=1
  echo "MY_DEBUG_LOG [1128 yundao] swap_mhc ON (recompute_plan -> swap_inputs=True)" >&2
else
  echo "MY_DEBUG_LOG [1128 yundao] swap_mhc OFF" >&2
fi

# ---- 命名（基底用 ${VAR:-} 读取，故此处生效）----
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-DSV41-4node-dapo17k-yundao-chunklogits-swapmhc}
export SNAPSHOT_SAVE=${SNAPSHOT_SAVE:-/efs_rl/m00899630/snapshots/1128_chunklogits_swapmhc_64_graph128}
export TRAIN_BSZ=${TRAIN_BSZ:-64}
export MY_ENV_DSV41_KV_CACHE_BYTES=${MY_ENV_DSV41_KV_CACHE_BYTES:-2073741824}
export MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES="[1,2,4,8,16,24,32,48,64,80,96,112,128]"

exec bash "$here/1126_dsv41_4node_dapo17k_yundao_opt_snapshot_v1.sh" "$@"
