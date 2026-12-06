#!/usr/bin/env bash
# [1206 cp4-fullfused] Common body for E1/E2/E3 + C1 (CP1 control).
# Caller must set TASK_NAME, SNAPSHOT_SAVE, THP_FLAG (1=THP off, 0=THP on).
# Optional, default preserves E1/E2 behavior:
#   MY_ENV_DSV41_CP_SIZE (default 4), MY_ENV_DSV41_SWAP_BLOCK_INPUT (default 0),
#   DYN_TOKEN_BUDGET (default 12288).
set -eo pipefail
: "${TASK_NAME:?TASK_NAME required}"
: "${SNAPSHOT_SAVE:?SNAPSHOT_SAVE required}"
: "${THP_FLAG:?THP_FLAG required}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/install_fullfused_ops.sh"

export TRAIN_BSZ=64
export MY_ENV_DSV41_KV_CACHE_BYTES=${MY_ENV_DSV41_KV_CACHE_BYTES:-2073741824}
export MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES=${MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES:-"[1,2,4,8,16,24,32,48,64,80,96,112,128]"}
# CP=4 for E1/E2/E3; C1 sets 1 to build the CP1+swap-on control (same base/overlay).
export MY_ENV_DSV41_CP_SIZE=${MY_ENV_DSV41_CP_SIZE:-4}
# [1206 swap] myHC block-input swap (ActStash). E1/E2 off; C1 sets 1 to build the
# CP1+swap-on control. fsdp_turbo_config.py reads exactly "1".
export MY_ENV_DSV41_SWAP_BLOCK_INPUT=${MY_ENV_DSV41_SWAP_BLOCK_INPUT:-0}
# [1206 dyn] dynamic-bsz per-GPU token budget for actor/rollout logprob.
# E1/E2/C1 default 12288 (frozen behavior); E3 passes 24576 explicitly.
export DYN_TOKEN_BUDGET=${DYN_TOKEN_BUDGET:-12288}
# [1206 refdyn] ref-only budget. Default = DYN_TOKEN_BUDGET (E1/E2/C1 unchanged).
# E3b raises it to 24576 so the ref log_prob runs ONE micro-batch: the offline
# ref engine onloads the full 16.97 GiB/rank model from pageable host per
# micro-batch (332 MB/s), so 2 mb/step costs ~2x the onload vs 1 mb/step.
export REF_DYN_TOKEN_BUDGET=${REF_DYN_TOKEN_BUDGET:-${DYN_TOKEN_BUDGET}}
# [1206 rolloutdyn] rollout logprob budget, kept separate so E4 can raise the
# actor budget without moving the rollout side. Default = DYN_TOKEN_BUDGET.
export ROLLOUT_DYN_TOKEN_BUDGET=${ROLLOUT_DYN_TOKEN_BUDGET:-${DYN_TOKEN_BUDGET}}
export MY_ENV_DSV41_FSDP_TURBO_OVERLAY=${MY_ENV_DSV41_FSDP_TURBO_OVERLAY:-/efs_rl/m00899630/workspace/fsdpturbo_cp_recomp}
export MY_ENV_DSV41_TND_RECOMPUTE_PLAN=1
export VERL_DSV41_MAX_BATCH_SIZE=32
export MY_ENV_DSV41_RL_TND_DEBUG=1
export MY_ENV_DSV41_STEPS=${MY_ENV_DSV41_STEPS:-100}
export SNAPSHOT_SAVE
export EXPERIMENT_NAME=${TASK_NAME}
export MY_ENV_DSV41_CHUNKED_LOGPROB=1
export MY_ENV_DSV41_HEAD_CAST=per_chunk
export MY_ENV_DSV41_HEAD_VOCAB_CHUNK=16384

# Full fused five: swiglu + rope + mhc_post + premix + compressor.
# H1 (ENGRAM_SHARE_MODEL=1) is already set by env_dsv41_yundao.sh:21.
export MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=1
export MY_ENV_DSV41_OPS_BACKEND="{\"mhc_post\":\"ascendc\",\"mhc_pre_sinkhorn_premix\":\"ascendc\"}"
export MY_ENV_TRAIN_FUSED_COMPRESSOR=1

# THP A/B: 1 = THP off (default), 0 = THP on. env_dsv41_yundao.sh uses
# ${MY_ENV_DSV41_DISABLE_THP:-1} after the 1206 rule-7.8 change, so this survives.
export MY_ENV_DSV41_DISABLE_THP=${THP_FLAG}

echo "MY_DEBUG_LOG [1206 cp4-fullfused] task=$TASK_NAME cp=$MY_ENV_DSV41_CP_SIZE swap_block=$MY_ENV_DSV41_SWAP_BLOCK_INPUT thp_off=$MY_ENV_DSV41_DISABLE_THP steps=$MY_ENV_DSV41_STEPS dyn_budget=$DYN_TOKEN_BUDGET ref_dyn_budget=$REF_DYN_TOKEN_BUDGET rollout_dyn_budget=$ROLLOUT_DYN_TOKEN_BUDGET snapshot=$SNAPSHOT_SAVE fused=swiglu,rope,mhc_post,premix,compressor" >&2

exec bash /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl/my_scripts/final/1203_1126_dsv41_4node_dapo17k_yundao_cp_base_v1.sh \
  ++actor_rollout_ref.actor.use_dynamic_bsz=True \
  ++actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${DYN_TOKEN_BUDGET} \
  ++actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_DYN_TOKEN_BUDGET} \
  ++actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ROLLOUT_DYN_TOKEN_BUDGET}
