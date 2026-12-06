#!/usr/bin/env bash
# E6: E3b verbatim + ONE change: MY_ENV_DSV41_SWAP_BLOCK_INPUT 0 -> 1 (mHC
# block-input/ActStash host swap ON, under CP4).
# Directive-2 question: C1b measured CP1+swap ON (UA 3.1x, host +173 GiB). Under
# CP4 the per-rank token volume is ~1/4, so the swap volume (and its host cost)
# should be ~1/4 of C1b's. This arm measures the CP4+swap-ON triple tradeoff:
# device alloc (expected lower), host memory (expected +40-60 GiB), UA time.
# If UA slows only slightly and alloc drops ~2 GiB, this is a viable alternative
# 100-step config with more device margin; if UA blows up it definitively closes
# the swap question under CP4.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export TASK_NAME=$(basename "$0" .sh)
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1206_cp4_fullfused_e6
export THP_FLAG=1
export MY_ENV_DSV41_CP_SIZE=4
export MY_ENV_DSV41_SWAP_BLOCK_INPUT=1
export DYN_TOKEN_BUDGET=12288
export REF_DYN_TOKEN_BUDGET=24576
source "$here/cp4_fullfused_common.sh"
