#!/usr/bin/env bash
# 唯一任务名: dsv41-4node-bs64-cp4-fullfused-e1-100step-1206
# Exp1: CP4 r6e baseline + full fused five (swiglu/rope/mhc_post/premix/compressor), THP off.
# Baseline: CP4 r6e 933.1/955.2 us/tok, host 1556.8/1564.5 GiB, max_alloc 44.67 GiB.
# Full-fused evidence: e3-premix-comp-r8-1204 3-step 470.5/566.9 us/tok (CP1, same fused set).
# Expected CP4+full fused: ~700-780 us/tok, host 1.57-1.61 TiB.
# Gate: first 3 steps and step30; stop if host step3>1.58 TiB, max_alloc>45, 207001,
#   premix/compressor not executed, or pearson<0.998 / KL>0.003.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export TASK_NAME=$(basename "$0" .sh)
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1206_cp4_fullfused_e1
export THP_FLAG=1
source "$here/cp4_fullfused_common.sh"
