#!/usr/bin/env bash
# One colocated rollout group with one expert shard per training rank.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
action=${1:-check}
if [[ "$action" == check ]]; then
    export RAY_ADDRESS=offline
elif [[ "$action" != run || -z ${RAY_ADDRESS:-} || $RAY_ADDRESS == local || $RAY_ADDRESS == offline ]]; then
    echo "Expected check or run with an existing Ray cluster" >&2
    exit 2
fi
if (($# > 1)); then echo "Use the documented configuration variables" >&2; exit 2; fi
: "${FSDPTURBO_ROOT:?Set FSDPTURBO_ROOT to the shared FSDPTurbo checkout}"
for file in "${MODEL_PATH:?}/config.json" "${TRAIN_FILE:?}" "${TEST_FILE:?}"; do
    [[ -f $file ]] || { echo "Missing file $file" >&2; exit 2; }
done
export NNODES=${NNODES:-8} NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-16} SAMPLE_N=8
export ACTOR_MASTER_DTYPE=${ACTOR_MASTER_DTYPE:-fp32}
for value in "$NNODES" "$NDEVICES_PER_NODE" "${GBS-1}"; do
    [[ $value =~ ^[1-9][0-9]{0,6}$ ]] || { echo "Invalid size $value" >&2; exit 2; }
done
[[ $ACTOR_MASTER_DTYPE =~ ^(fp32|bf16)$ ]] || { echo "Expected fp32 or bf16 master weights" >&2; exit 2; }
world=$((NNODES * NDEVICES_PER_NODE))
export GBS=${GBS:-$((48 * world))}
if ((GBS % SAMPLE_N || GBS % world || 384 % world || world < 2)); then
    echo "GBS must divide into groups of $SAMPLE_N and $world ranks. EP must evenly shard 384 experts." >&2
    exit 2
fi
export FSDP_SIZE=$world EP_SIZE=$world EFSDP_SIZE=1 TP_SIZE=1 CP_SIZE=1
export GEN_TP=1 GEN_DP=$world GEN_EP=$world TRAIN_BSZ=$((GBS / SAMPLE_N))
export MAX_PROMPT_LEN=2048 MAX_RESPONSE_LEN=6144 TOTAL_STEPS=3
export ACTOR_DYN_TOKEN_BUDGET=8192 REF_DYN_TOKEN_BUDGET=8192
export CUDAGRAPH_CAPTURE_SIZES='[1,2,3,4,6,8,10,12,14,16,20,24,32,48]' KV_CACHE_BYTES=2147483648
export EXPERIMENT_NAME="DSV41-TP1-EP${world}-${ACTOR_MASTER_DTYPE}-GBS${GBS}-colocate_async"
export VERL_DSV41_TP1=1 VERL_DSV41_LOCAL_EXPERT_EXPORT=1 HCCL_BUFFSIZE=128
export VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE=${VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE:-1792}
[[ $VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE =~ ^[1-9][0-9]{0,5}$ ]] || { echo "Invalid rollout HCCL buffer" >&2; exit 2; }
if [[ ${VERL_DSV41_NUMA_NODES:-} == off ]]; then unset VERL_DSV41_NUMA_NODES; fi
if [[ $action == check ]]; then
    export WORLD_SIZE=$world RANK=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
fi
concurrency=$(( GBS > 4096 ? GBS + 16 : 4112 ))

actor=actor_rollout_ref.actor
ref=actor_rollout_ref.ref
rollout=actor_rollout_ref.rollout
engine=$rollout.engine_kwargs.vllm
memory=$actor.fsdp_config.turbo_config.memory
runtime=ray_kwargs.ray_init.runtime_env.env_vars
args=(
    trainer.v1.trainer_mode=colocate_async trainer.resume_mode=disable
    ++trainer.v1.colocate_async.watermark_batches=1 ++trainer.v1.colocate_async.carry_groups=48
    data.dataloader_num_workers=0 actor_rollout_ref.model.trust_remote_code=false
    "$actor.entropy_checkpointing=false" "++$actor.fsdp_config.entropy_checkpointing=true"
    "++$ref.entropy_from_logits_with_chunking=true" "++$ref.fsdp_config.entropy_from_logits_with_chunking=true"
    # The DSV4.1 adapter materializes from turbo_config.model.torch_dtype.
    "$actor.fsdp_config.model_dtype=$ACTOR_MASTER_DTYPE"
    "++$actor.fsdp_config.turbo_config.model.torch_dtype=$ACTOR_MASTER_DTYPE"
    "$actor.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16"
    "$actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
    "$ref.fsdp_config.model_dtype=bf16" "++$ref.fsdp_config.turbo_config.model.torch_dtype=bf16"
    "$ref.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16"
    "$rollout.dtype=bfloat16" "++$rollout.agent.default_agent_loop=single_turn_agent"
    "$ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
    "$actor.fsdp_config.turbo_config.distributed.ep_plan.moe_num_chunks=8"
    "~$memory.recompute_plan"
    "++$memory.recompute_plan={apply_modules:['model.layers.{*}'],flatten_inputs:true,early_stop:false,swap_inputs:true}"
    "++$memory.swap_plan.pin_memory=false"
    "$rollout.log_prob_max_token_len_per_gpu=8192"
    "$rollout.load_format=safetensors"
    "$rollout.max_num_batched_tokens=3072"
    "$rollout.ray_actor_max_concurrency=$concurrency" "$rollout.checkpoint_engine.update_weights_bucket_megabytes=128"
    "++$engine.engram_config.cpu_offload=true" "++$engine.engram_config.dp_shared_memory=false"
    "++$engine.model_loader_extra_config.enable_multithread_load=true"
    "++$engine.model_loader_extra_config.num_threads=8" "++$engine.safetensors_load_strategy=lazy"
    "++$engine.async_scheduling=true" "++$engine.enable_scale_out=true"
    "++$engine.additional_config.multistream_overlap_shared_expert=false"
    "++$runtime.DSV41_NATIVE_DP_BALANCE='1'"
    "++$runtime.VERL_DSV41_TP1='1'" "++$runtime.VERL_DSV41_LOCAL_EXPERT_EXPORT='1'"
    "++$runtime.VLLM_ASCEND_CLIPPED_SWIGLU_FUSED='${VLLM_ASCEND_CLIPPED_SWIGLU_FUSED:-1}'"
    "++$runtime.VLLM_ASCEND_ENABLE_FLASHCOMM1='${VLLM_ASCEND_ENABLE_FLASHCOMM1:-0}'"
    "++$runtime.VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE='$VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE'"
    "++$runtime.HCCL_BUFFSIZE='128'" "++$runtime.VERL_DISABLE_THP='1'"
    "++$runtime.MY_ENV_DSV41_DISABLE_THP='1'"
    "++$runtime.FSDP_TURBO_ENGRAM_SHARE_MODEL='1'" "++$runtime.FSDP_TURBO_SWAP_HOST_PINNED='0'"
)
# Optional. EP_LAYOUT must point to a shared 40 x 384 JSON placement.
for key in VERL_DSV41_EP_LAYOUT VERL_DSV41_NUMA_NODES VERL_DSV41_REF_CACHE_LAYERS; do
    if [[ -n ${!key:-} ]]; then
        args+=("++$runtime.$key='${!key}'")
    fi
done
if [[ -n ${TOKENIZER_PATH:-} ]]; then
    args+=("actor_rollout_ref.model.tokenizer_path=$TOKENIZER_PATH")
fi

if [[ ${DSV41_CHECKED_OUTPUT:-0} == 1 ]]; then
    args+=("++$runtime.DSV41_CHECKED_OUTPUT='1'" "++$runtime.TP1_ATTEMPT='$TP1_ATTEMPT'")
fi
exec bash "$here/run_deepseek_v4_1_flash_fsdp_turbo.sh" "--tp1-$action" "${args[@]}"
