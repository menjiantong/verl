#!/usr/bin/env bash
# 唯一任务名: dsv41-4node-bs64-cp4-fullfused-refdyn24576-e3b-100step-1206
# E3b: E1 verbatim + ONE change: ref log_prob dyn budget 12288 -> 24576.
# Why (measured, not guessed): the ref engine onloads the full 16.97 GiB/rank
# FSDP-offloaded model from pageable host memory per micro-batch (332 MB/s).
# At dyn 12288 the ref runs 2 micro-batches (~21k tokens/rank) => 2 onloads;
# 24576 fits them into 1 micro-batch => 1 onload, halving the ref H2D cost.
# E1 (THP off) ref 140.5/159.7 s vs olp 60.3/70.5 s (steps 2/3); E2 (THP on)
# ref 56.8/64.8 s proves the gap is the pageable copy, but global THP wrecks
# UA (417/497/700 s). This arm fixes ref without touching actor/rollout.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export TASK_NAME=$(basename "$0" .sh)
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1206_cp4_fullfused_refdyn_e3b
export THP_FLAG=1
export MY_ENV_DSV41_CP_SIZE=4
export MY_ENV_DSV41_SWAP_BLOCK_INPUT=0
export DYN_TOKEN_BUDGET=12288
export REF_DYN_TOKEN_BUDGET=24576
source "$here/cp4_fullfused_common.sh"
