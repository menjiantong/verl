#!/usr/bin/env bash
# DeepSeek-V4.1-Flash / A3 / r184. One shared run directory, one driver.
# check (default) only resolves and checks the recipe. No SSH or implicit Ray stop.
set -euo pipefail
umask 077

usage() {
    cat <<'HELP'
RUN_DIR=/shared/new-directory bash run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh check
# Set the same RUN_DIR, VC_WORKER_HOSTS (8 comma-separated IPv4s, head first)
# and RAY_PORT (default 6481) on all hosts. Use the same image and mounts.
bash run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh node   # foreground, once per host
bash run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh run    # once on the head
Paths: DSV41_RUNTIME, DSV41_INPUTS, MODEL_PATH, TOKENIZER_PATH, TRAIN_FILE,
       TEST_FILE, VERL_DSV41_EP_LAYOUT. Defaults are documented next to the script.
HELP
}
fail() { printf '%s\n' "$*" >&2; exit 2; }
action=${1:-check}
(( $# <= 1 )) || fail "Pass just one action. See --help."
case "$action" in
    -h|--help) usage; exit 0 ;;
    check|node|run) ;;
    *) usage >&2; exit 2 ;;
esac
: "${RUN_DIR:?Set RUN_DIR to a fresh absolute shared path and run check first}"
root=$(cd -- "$(dirname -- "$0")/../../../.." && pwd -P)
rt=${DSV41_RUNTIME:-$root}
inputs=${DSV41_INPUTS:-$root/inputs}
export MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-bf16}
export TOKENIZER_PATH=${TOKENIZER_PATH:-$inputs/tokenizer}
export TRAIN_FILE=${TRAIN_FILE:-$inputs/paired.parquet} TEST_FILE=${TEST_FILE:-$inputs/dapo_math_val_64.parquet}
export VERL_DSV41_EP_LAYOUT=${VERL_DSV41_EP_LAYOUT:-$inputs/layout.json}
export FSDPTURBO_ROOT=$rt/FSDPTurbo
validator=$rt/verl/examples/ascend_extras/grpo_trainer/validate_dsv41_tp1.py
plugin=$rt/vllm-ascend/vllm_ascend
for p in "$RUN_DIR" "$rt" "$MODEL_PATH" "$TOKENIZER_PATH" "$TRAIN_FILE" "$TEST_FILE" "$VERL_DSV41_EP_LAYOUT"; do
    [[ $p =~ ^/[a-zA-Z0-9._/-]+$ ]] || fail "Use absolute paths without spaces or Hydra punctuation: $p"
done
for p in "$MODEL_PATH/config.json" "$TOKENIZER_PATH/tokenizer.json" "$TRAIN_FILE" "$TEST_FILE" \
         "$VERL_DSV41_EP_LAYOUT" "$validator" "$FSDPTURBO_ROOT/fsdp_turbo/fsdp_turbo.py" \
         "$rt/vllm/vllm/_version.py" "$rt/vllm/vllm/v1/engine/dsv41_output.py" \
         "$plugin/_build_info.py" "$plugin/_version.py" "$plugin"/vllm_ascend_C*.so \
         "$plugin/lib/libvllm_ascend_kernels.so" "$plugin/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"; do
    [[ -s $p ]] || fail "Missing r184 dependency: $p"
done
v1=$rt/verl/verl/trainer/ppo/v1
grep -q 'DSV41_LIMITED_DISPATCH' "$v1/streaming_dataloader.py" &&
    grep -q 'carry_groups' "$v1/streaming_dataloader.py" &&
    grep -q '("sync", "colocate_async")' "$v1/trainer_base.py" || fail "Need r184 bounded carry and async Ref-first support"

# Keep the selected sources ahead of any editable image installs on every host.
site=${DSV41_SITE_PACKAGES:-$(python3 -c 'import sys; print(f"{sys.base_prefix}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")')}
export PYTHONPATH="$FSDPTURBO_ROOT:$rt/tq:$rt/local-packages:$rt/verl:$rt/vllm:$rt/vllm-ascend:$site"
if [[ -n ${ASCEND_HOME_PATH:-} ]]; then
    export PYTHONPATH="$PYTHONPATH:$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe"
fi
export LD_LIBRARY_PATH="$plugin/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for vendor in custom_exp_transformer custom_li_transformer custom_transformer; do
    dir=${ASCEND_OPP_PATH:-}/vendors/$vendor
    [[ -f $dir/op_api/lib/libcust_opapi.so ]] || continue
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}$dir"
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$dir/op_api/lib"
done
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
unset VERL_DSV41_MIN_MICROBATCHES DSV41_TRAIN_HOT1 VERL_DSV41_STOP_AFTER_LAST_ROLLOUT TP1_CONFIG_OUT
unset HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
export NNODES=8 NDEVICES_PER_NODE=16 GBS=4096 SAMPLE_N=8 ACTOR_MASTER_DTYPE=fp32
export VERL_DSV41_TP1=1 VERL_DSV41_LOCAL_EXPERT_EXPORT=1 VERL_DSV41_REF_FIRST=1
export VERL_DSV41_NUMA_NODES=auto VERL_DSV41_REF_CACHE_LAYERS=20 VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE=1792
export VERL_DISABLE_THP=1 MY_ENV_DSV41_DISABLE_THP=1 FSDP_TURBO_ENGRAM_SHARE_MODEL=1 FSDP_TURBO_SWAP_HOST_PINNED=0
export FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=3 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TORCH_NPU_DEVICE_CAPABILITY=8.0
export DSV41_CHECKED_OUTPUT=1 TP1_ATTEMPT="$RUN_DIR" VERL_DSV41_GC_RUN_DIR="$RUN_DIR" VERL_LOG_DIR="$RUN_DIR"
export HCCL_BUFFSIZE=128 HCCL_CONNECT_TIMEOUT=1500 HCCL_EXEC_TIMEOUT=3600 HCCL_ASYNC_ERROR_HANDLING=0
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000 TASK_QUEUE_ENABLE=1 OMP_NUM_THREADS=10 OMP_PROC_BIND=false
export VLLM_VERSION=0.30.0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 VLLM_LOG_STATS_INTERVAL=2
export VLLM_ASCEND_CLIPPED_SWIGLU_FUSED=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=0 VLLM_ASCEND_ENABLE_NZ=0
export VLLM_ALL2ALL_BACKEND=flashinfer_all2allv VLLM_DISABLE_COMPILE_CACHE=1 MY_ENV_VLLM_VIT_ATTN_OP=fa
export RAY_memory_usage_threshold=0.99 RAY_memory_monitor_refresh_ms=1000 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0
export RAY_PORT=${RAY_PORT:-6481}
[[ $RAY_PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( RAY_PORT <= 65535 )) || fail "Invalid RAY_PORT"
export RAY_TMPDIR="/tmp/dsv41-ray-$RAY_PORT"
cache="/var/tmp/dsv41-8n/$RAY_PORT/$(hostname)"
export TORCH_EXTENSIONS_DIR=$cache/torch_extensions TRITON_CACHE_DIR=$cache/triton TORCHINDUCTOR_CACHE_DIR=$cache/inductor
export VLLM_CACHE_ROOT=$cache/vllm XDG_CACHE_HOME=$cache/xdg
ulimit -n 1048576 2>/dev/null || true

# Run check once. Recipe and data fingerprints are shared by all eight nodes.
carry=48
fingerprint() {
    sha256sum -- "$script" "$TRAIN_FILE" "$TEST_FILE" "$VERL_DSV41_EP_LAYOUT" "$MODEL_PATH/config.json" \
        "$TOKENIZER_PATH/tokenizer.json" "$validator" "$v1/streaming_dataloader.py" "$v1/trainer_base.py" "$RUN_DIR/carry-groups"
}
script=$(realpath -- "$0")
if [[ $action == check ]]; then
    mkdir -p -- "$(dirname -- "$RUN_DIR")"
    mkdir -- "$RUN_DIR" || fail "Use a fresh RUN_DIR. Existing results will not be overwritten."
    mkdir -- "$RUN_DIR/transport" "$RUN_DIR/gc-audit" "$RUN_DIR/replay-endpoints"
    printf '%s\n' "$carry" > "$RUN_DIR/carry-groups"
else
    [[ -s $RUN_DIR/ready.sha256 && -s $RUN_DIR/resolved.yaml && -d $RUN_DIR/transport && -d $RUN_DIR/gc-audit ]] || fail "Run check first"
    { fingerprint; sha256sum "$RUN_DIR/resolved.yaml"; } | cmp -s - "$RUN_DIR/ready.sha256" ||
        fail "Script, data, configuration or runtime paths changed since check"
    [[ $(<"$RUN_DIR/carry-groups") == "$carry" ]] || fail "Carry limit changed"
    [[ ! -e $RUN_DIR/driver.log ]] || fail "This run directory has already been used"
    : "${VC_WORKER_HOSTS:?Set 8 comma-separated node IPs, head first}"
    : "${ASCEND_HOME_PATH:?Load the Ascend environment on every node}"
    export VC_WORKER_HOSTS
    info=$(python3 - <<'PY'
import ipaddress, os, psutil, socket
hosts = os.environ["VC_WORKER_HOSTS"].split(",")
if len(hosts) != 8 or len(set(hosts)) != 8 or any(str(ipaddress.IPv4Address(h)) != h for h in hosts):
    raise SystemExit("Expected eight unique IPv4 addresses")
local = [(hosts.index(a.address), a.address, nic) for nic, addrs in psutil.net_if_addrs().items()
         for a in addrs if a.family == socket.AF_INET and a.address in hosts]
if len(local) != 1:
    raise SystemExit(f"Expected exactly one local cluster interface, found {local}")
print(*local[0])
PY
)
    read -r VC_TASK_INDEX MY_IP NIC <<< "$info"
    export VC_TASK_INDEX MY_IP NIC MA_NUM_HOSTS=8 FULL384_NODE_IPS="${VC_WORKER_HOSTS//,/ }" VLLM_HOST_IP=$MY_IP
    export GLOO_SOCKET_IFNAME=$NIC HCCL_SOCKET_IFNAME=$NIC HCCL_IF_IP=$MY_IP TP_SOCKET_IFNAME=$NIC
    export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
    [[ $ASCEND_RT_VISIBLE_DEVICES == 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 ]] || fail "Expected all 16 local dies in order"
    unset TORCH_DEVICE_BACKEND_AUTOLOAD RAY_AUTH_TOKEN
    export RAY_ADDRESS="${VC_WORKER_HOSTS%%,*}:$RAY_PORT" RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$RUN_DIR/.ray-token"
fi
cd -- "$RUN_DIR"
if [[ $action == node ]]; then
    flags=(--block --resources='{"NPU":16}' --node-ip-address="$MY_IP" --num-cpus=64
           --disable-usage-stats --object-store-memory=8000000000)
    if (( VC_TASK_INDEX == 0 )); then
        python3 -c 'import secrets; open(".ray-token", "x").write(secrets.token_hex(32) + "\n")'
        printf '%s\n' "$VC_WORKER_HOSTS:$RAY_PORT" > cluster
        flags+=(--head --port="$RAY_PORT" --include-dashboard=false --no-monitor)
    else
        for ((i=0; i<90; i++)); do [[ ! -s cluster ]] || break; sleep 2; done
        [[ -s cluster && $(<cluster) == "$VC_WORKER_HOSTS:$RAY_PORT" ]] || fail "Head not ready or host order differs"
        python3 - <<'PY'
import os, socket, time
host, port = os.environ["RAY_ADDRESS"].split(":")
for _ in range(90):
    try:
        with socket.create_connection((host, int(port)), timeout=2):
            break
    except OSError:
        time.sleep(2)
else:
    raise SystemExit("Ray head did not start")
PY
        flags+=(--address="$RAY_ADDRESS")
    fi
    exec python3 -m ray.scripts.scripts start "${flags[@]}"
fi

# One prompt group contains eight completions. All three token budgets are per die.
batch=$((GBS / SAMPLE_N))
model=actor_rollout_ref.model
actor=actor_rollout_ref.actor
ref=actor_rollout_ref.ref
roll=actor_rollout_ref.rollout
engine=$roll.engine_kwargs.vllm
env=ray_kwargs.ray_init.runtime_env.env_vars
args=(
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
    "data.train_files=$TRAIN_FILE" "data.val_files=$TEST_FILE" "data.train_batch_size=$batch" data.val_batch_size=8
    data.dataloader_num_workers=0 data.max_prompt_length=2048 data.max_response_length=6144
    data.filter_overlong_prompts=false data.truncation=error data.shuffle=false +data.apply_chat_template_kwargs.enable_thinking=false
    "$model.path=$MODEL_PATH" "$model.tokenizer_path=$TOKENIZER_PATH" "$model.trust_remote_code=false"
    "$model.use_remove_padding=true" "$model.enable_gradient_checkpointing=false" "$model.use_fused_kernels=false"
    "$actor.optim.lr=5e-6" "$actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer"
    "$actor.optim.optimizer=AdamWSwap" "$actor.optim.override_optimizer_config={mem_fraction_static:0.5}"
    "$actor.ppo_mini_batch_size=$batch" "$actor.ppo_micro_batch_size_per_gpu=1"
    "$actor.use_dynamic_bsz=true" "$actor.ppo_max_token_len_per_gpu=8192"
    "$actor.use_kl_loss=true" "$actor.kl_loss_coef=0.001" "$actor.entropy_coeff=0"
    "++$actor.entropy_checkpointing=false" "++$actor.fsdp_config.entropy_checkpointing=true"
    "$actor.fsdp_config.offload_policy=false" "$actor.fsdp_config.param_offload=false" "$actor.fsdp_config.optimizer_offload=false"
    "$ref.log_prob_micro_batch_size_per_gpu=1" "$ref.log_prob_use_dynamic_bsz=true" "$ref.log_prob_max_token_len_per_gpu=8192"
    "$ref.fsdp_config.offload_policy=true" "$ref.fsdp_config.param_offload=true"
    "++$ref.fsdp_config.entropy_from_logits_with_chunking=true"
)
ops='{mhc_post:ascendc,mhc_pre_sinkhorn_premix:ascendc,clipped_swiglu:ascendc,compressor:ascendc,inplace_rope:ascendc,engram_gate:eager,lightning_indexer_v2:ascendc,sparse_lightning_indexer:ascendc,partial_rope:ascendc}'
for role in "$actor" "$ref"; do
    dtype=bf16
    if [[ $role == "$actor" ]]; then dtype=$ACTOR_MASTER_DTYPE; fi
    fsdp=$role.fsdp_config
    turbo=$fsdp.turbo_config
    mesh=$turbo.distributed
    args+=(
        "$role.strategy=fsdp_turbo_dsv41" "$role.use_torch_compile=false" "++$role.entropy_from_logits_with_chunking=true"
        "$fsdp.model_dtype=$dtype" "++$turbo.model.torch_dtype=$dtype" "$fsdp.reshard_after_forward=true" "$fsdp.use_torch_compile=false"
        "$mesh.fully_shard_parallel_size=128" "$mesh.expert_parallel_size=128" "$mesh.expert_fully_shard_parallel_size=1"
        "$mesh.tensor_parallel_size=1" "$mesh.ulysses_parallel_size=1" "+$mesh.kv_allgather_parallel_size=1"
        "$mesh.fsdp_plan.param_dtype=bf16" "$mesh.fsdp_plan.reduce_dtype=fp32" "$mesh.fsdp_plan.output_dtype=null"
        "+$mesh.fsdp_plan.apply_modules={model.embed:{},model.layers.\{*\}:{},model.norm:{},model.head:{}}"
        "+$mesh.fsdp_plan.hook_modules=['model.layers.{*}']" "++$mesh.fsdp_plan.ignored_modules=['model.vision','model.aligner']"
        "+$mesh.fsdp_plan.cast_forward_inputs=false" "+$mesh.fsdp_plan.pin_memory=false"
        "+$mesh.ep_plan.apply_modules=['model.layers.{*}.ffn.experts']"
        "+$turbo.model.use_sparse_flash_attn=true" "+$turbo.model.engram_storage_backend=host_offload"
        "+$turbo.model.use_fused_clipped_swiglu=true" "++$turbo.model.head_cast=per_chunk" "++$turbo.model.head_vocab_chunk=16384"
        "+$turbo.ops=$ops" "+$turbo.data.sfa_layout=TND" "+$turbo.data.max_seq_length=8192"
    )
done
turbo=$actor.fsdp_config.turbo_config
args+=(
    "+$turbo.distributed.ep_plan.dispatcher=chunkmoe" "+$turbo.distributed.ep_plan.moe_num_chunks=8"
    "+$turbo.distributed.ep_plan.chunk_moe_recompute=true" "+$ref.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=all2all"
    "+$turbo.memory.recompute=true" "++$turbo.memory.swap_plan.pin_memory=false"
    "++$turbo.memory.recompute_plan={apply_modules:['model.layers.{*}'],flatten_inputs:true,early_stop:false,swap_inputs:true}"

    "$roll.name=vllm" "$roll.mode=async" "$roll.dtype=bfloat16" "$roll.load_format=safetensors"
    "$roll.tensor_model_parallel_size=1" "$roll.data_parallel_size=128" "$roll.expert_parallel_size=128"
    "$roll.n=$SAMPLE_N" "$roll.ignore_eos=false" "$roll.disable_log_stats=false"
    "$roll.log_prob_micro_batch_size_per_gpu=1" "++$roll.log_prob_max_token_len_per_gpu=8192"
    "++$roll.agent.default_agent_loop=single_turn_agent" "$roll.gpu_memory_utilization=0.6"
    "$roll.max_model_len=8192" "$roll.max_num_batched_tokens=3072" "$roll.max_num_seqs=256"
    "$roll.enable_chunked_prefill=true" "$roll.enable_prefix_caching=false" "$roll.enforce_eager=false"
    "$roll.cudagraph_capture_sizes=[1,2,3,4,6,8,10,12,14,16,20,24,32,48]"
    "$roll.checkpoint_engine.update_weights_bucket_megabytes=128" "$roll.ray_actor_max_concurrency=4112"
    "+$engine.kv_cache_memory_bytes=2147483648" "+$engine.compilation_config.cudagraph_mode=FULL_DECODE_ONLY"
    "+$engine.additional_config.mc2_comm_alg=fullmesh_v2" "++$engine.additional_config.multistream_overlap_shared_expert=false"
    "+$engine.additional_config.ascend_compilation_config.enable_static_kernel=false"
    "+$engine.additional_config.ascend_compilation_config.enable_npugraph_ex=true"
    "+$engine.additional_config.rl_config.enabled=true" "+$engine.additional_config.rl_config.enable_batch_invariant=true"
    "++$engine.engram_config.cpu_offload=true" "++$engine.engram_config.dp_shared_memory=false"
    "++$engine.model_loader_extra_config.enable_multithread_load=true" "++$engine.model_loader_extra_config.num_threads=8"
    "++$engine.safetensors_load_strategy=lazy" "++$engine.async_scheduling=true" "++$engine.enable_scale_out=true"

    trainer.project_name=GRPO-DeepSeekV41 trainer.experiment_name=DSV41-TP1-EP128-fp32-GBS4096-colocate_async
    'trainer.logger=[console]' "trainer.nnodes=$NNODES" "trainer.n_gpus_per_node=$NDEVICES_PER_NODE"
    trainer.critic_warmup=0 trainer.balance_batch=false trainer.total_epochs=1000 trainer.total_training_steps=3
    trainer.val_before_train=false trainer.save_freq=-1 trainer.test_freq=-1 trainer.resume_mode=disable
    "trainer.default_local_dir=$RUN_DIR/checkpoints" trainer.use_v1=true trainer.v1.trainer_mode=colocate_async
    ++trainer.v1.colocate_async.watermark_batches=1 "++trainer.v1.colocate_async.carry_groups=$carry"
    trainer.v1.sampler.sync_refill_failed_groups=true
    "++$env.PYTHONPATH='$PYTHONPATH'" "++$env.DSV41_NATIVE_DP_BALANCE='1'"
)
# Pass worker options explicitly even when Ray starts with a minimal environment.
for key in VERL_DSV41_TP1 VERL_DSV41_REF_FIRST VERL_DSV41_GC_RUN_DIR VERL_DSV41_LOCAL_EXPERT_EXPORT VLLM_ASCEND_CLIPPED_SWIGLU_FUSED VLLM_ASCEND_ENABLE_FLASHCOMM1 \
           VERL_DSV41_ROLLOUT_HCCL_BUFFSIZE HCCL_BUFFSIZE VERL_DISABLE_THP MY_ENV_DSV41_DISABLE_THP FSDP_TURBO_ENGRAM_SHARE_MODEL \
           FSDP_TURBO_SWAP_HOST_PINNED VERL_DSV41_EP_LAYOUT VERL_DSV41_NUMA_NODES VERL_DSV41_REF_CACHE_LAYERS DSV41_CHECKED_OUTPUT TP1_ATTEMPT; do
    args+=("++$env.$key='${!key}'")
done
resolve_recipe() {
    RAY_ADDRESS=offline WORLD_SIZE=128 RANK=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TP1_CONFIG_OUT="$1" \
        python3 -B "$validator" check "${args[@]}"
}
if [[ $action == check ]]; then
    resolve_recipe "$RUN_DIR/resolved.yaml"
    python3 - "$TRAIN_FILE" "$((3 * batch + carry))" <<'PY'
from importlib.util import find_spec
import sys
import pyarrow.parquet as pq

tq = find_spec("transfer_queue")
if tq is None:
    raise SystemExit("Install TransferQueue in the image or provide DSV41_RUNTIME/tq/transfer_queue")
print(f"TransferQueue source {tq.origin}")
n = pq.ParquetFile(sys.argv[1]).metadata.num_rows
if n < int(sys.argv[2]):
    raise SystemExit(f"Need at least {sys.argv[2]} prompts for three steps with carry, got {n}")
PY
    fingerprint > ready.tmp
    sha256sum "$RUN_DIR/resolved.yaml" >> ready.tmp
    mv ready.tmp ready.sha256
    echo "Ready: $RUN_DIR (colocate_async, watermark=1, carry=$carry groups)"
    exit 0
fi
[[ $VC_TASK_INDEX == 0 && -s .ray-token && -s cluster && $(<cluster) == "$VC_WORKER_HOSTS:$RAY_PORT" ]] ||
    fail "Run on the registered head using the same node list, port and RUN_DIR"
tmp=$(mktemp -d "$RUN_DIR/.verify.XXXXXXXX")
trap 'rm -f -- "$tmp/config.yaml"; rmdir -- "$tmp"' EXIT
resolve_recipe "$tmp/config.yaml"
cmp -- resolved.yaml "$tmp/config.yaml" || fail "Runtime configuration differs from check"
# Allow for Ray startup. Avoid consuming the run directory if a host is late.
timeout 540 python3 - <<'PY'
import os, time
import ray
expected = {host: 16 for host in os.environ["VC_WORKER_HOSTS"].split(",")}
ray.init(address=os.environ["RAY_ADDRESS"], log_to_driver=False)
try:
    previous = None
    while True:
        alive = [node for node in ray.nodes() if node["Alive"]]
        counts = {node["NodeManagerAddress"]: node["Resources"].get("NPU", 0) for node in alive}
        if counts != previous:
            print("Ray hosts", counts, flush=True)
            previous = counts
        if set(counts) - set(expected) or len(alive) != len(counts):
            raise SystemExit("Unexpected or duplicate Ray hosts")
        if counts == expected and ray.available_resources().get("NPU", 0) >= 128:
            break
        time.sleep(5)
finally:
    ray.shutdown()
PY
# The validator rechecks resources immediately before executing main_ppo.
(set -o noclobber; : > driver.log) || fail "A driver has already been submitted"
python3 -B "$validator" run "${args[@]}" 2>&1 | tee -a driver.log
