#!/usr/bin/env bash
# =============================================================================
# [1203 CP base v1] 1126 云道基座的 CP 能力拷贝（逐字继承 + 仅下列改动）
#
# 用途：供 1203 CP 臂（dsv41-4node-bs64-cp4-*）exec；CP_SIZE=1 时行为与 1126 相同：
#   1) CP_SIZE=1 -> ${MY_ENV_DSV41_CP_SIZE:-1}
#   2) TND pad 2 -> ${MY_ENV_DSV41_RL_TND_PAD_MULTIPLE:-2}
#   3) PYTHONPATH 的 FSDPTurbo 段可用 MY_ENV_DSV41_FSDP_TURBO_OVERLAY 覆盖
#      （合并树 cf30b14+ac5da6a 用 PYTHONPATH 前置生效，与苏州 v3 同法）
#   4) 透传守卫 kv_allgather_parallel_size 由「必须=1」放宽为「必须=CP_SIZE」
#   5) CP>1 时：导出 CP_PAD_MULTIPLE(=CP)/CP_KEEP_TRAIN_MODE=1/CP_GATHER_OUTPUT=1，
#      并追加 actor+ref 的 turbo_config.data.sfa_layout=TND 与
#      turbo_config.distributed.kv_allgather_parallel_size=CP
#      （fsdp_turbo_config.py:928 tnd_enabled 只认 data.sfa_layout；
#        ref 必须同值：ParallelState 单例只认第一次构造）
# 其余（形状/图/KV/chunkmoe/mhc/快照/优化器/拓扑/守卫）与 1126 逐字相同。
# 代码线：verl 5b0d2d26 / FSDPTurbo cf30b14（overlay 可换合并树）
# 验证：bash -n PASS + diff 仅本块改动（见 worklog_20261203_dyn_cp_preexp）
# =============================================================================
# =============================================================================
# [1126 优化+全rank快照 v1] DSV4.1 4机×16卡 DAPO-17k（云道平台拉起）
#
# 基线：1125_dsv41_4node_dapo17k_yundao_colocate_async_tnd_fix_pin_swiglu.sh
#       （= 4机 colocate_async + TND + Swiglu优化 + fix ref pin memory）
#
# 本臂相对基线的**全部**差异见下方 "1126 优化+快照" 说明块（A 重算子层 /
# B MoE chunkmoe 分块+块内重算 / C mHC 分块+fp32复用 / D 全 rank 快照输出）。
# 用法保持不变：平台按 ModelArts rank 拉起，rank0 跑训练，其余 join 后驻留。
# =============================================================================
set -eo pipefail

here=$(cd "$(dirname "$0")" && pwd)

# ---- 云道 rank 信息：必须在 source env 之前（env_dsv41_yundao.sh 里 NNODES 写死为 1）----
export NNODES=${MA_NUM_HOSTS:-1}
export NODE_RANK=${VC_TASK_INDEX:-0}
# 作业容器只有 172.16.x/eth0（证据：1110 8 机 driver 日志 node0-7 Net 行），devserver 的
# 首个地址才是 7.150.x。env_dsv41_yundao_930.sh 的 MY_IP 探测只认 7.x，在作业容器里会得到
# 空值。这里先按首地址定 MY_IP，两种环境都对：作业容器 172.16.x、裸机 devserver 7.150.x。
export MY_IP=${MY_IP:-$(hostname -I | awk '{print $1}')}
# VC_WORKER_HOSTS 首项是平台给的 worker-0 主机名（形如 ma-job-...-worker-0...），不是 IP，
# 直接原样用作 Ray head 地址（1110 8 机就是这样起的）。
HEAD_HOST=${VC_WORKER_HOSTS%%,*}
if [ "$NNODES" -gt 1 ] && [ -z "$HEAD_HOST" ]; then
  echo "MY_DEBUG_LOG [yundao] no_head nnodes=$NNODES (VC_WORKER_HOSTS unset)" >&2
  exit 2
fi

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export VLLM_ASCEND_CLIPPED_SWIGLU_FUSED=${VLLM_ASCEND_CLIPPED_SWIGLU_FUSED:-1}



# ---- sleep L2（必须在 ray start 之前导出：worker 进程继承 raylet 环境） ----
export MY_ENV_DSV41_SLEEP_LEVEL=${MY_ENV_DSV41_SLEEP_LEVEL:-2}
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=${MY_ENV_VLLM_SLEEP_PIN_MEMORY:-0}
# vLLM 日志级别：constants_ppo.py 的 get_ppo_ray_runtime_env() 会把“启动 shell 已设置”的
# 同名变量从 runtime_env 中剔除（constants_ppo.py:125-127），因此这里导出即生效（不被
# 硬编码的 WARN 覆盖）。默认 INFO：采集 vLLM 初始化 15 min 的分段（权重加载/编译/图捕获）。
# 长跑嫌吵可 export VLLM_LOGGING_LEVEL=WARN 覆盖。
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
# swapopt 旋钮；step 内换入批次占“空闲显存”的比例。
# v1_1 用 0.03 在首个 optimizer step 断言：运行时树 ping-pong 需同时准入 2 个 141.56M
# 元素的融合专家参数（283.1M 元素）⇒ step 时刻空闲 ≥1.1325 GB/f；0.5 ⇒ ≥2.27 GB。
# 已核对 f 只作准入阈值与分块预算（后者恒被 4M 封顶），调大不增加实际驻留（峰值 1.13 GB）。
export MY_ENV_DSV41_SWAP_MEM_FRACTION=${MY_ENV_DSV41_SWAP_MEM_FRACTION:-0.5}
export MY_ENV_DSV41_SWAP_PARAM_PREFETCH=${MY_ENV_DSV41_SWAP_PARAM_PREFETCH:-0}
# 主机矩用 pageable（见基线文件头）；=1 回退到 pinned
export MY_ENV_DSV41_SWAP_HOST_PINNED=${MY_ENV_DSV41_SWAP_HOST_PINNED:-0}

# ---- 步数必须在 source 之前定：env_dsv41_yundao.sh 会把它默认成 200 ----
# [1126 快照臂] 默认 1 步：profiler.steps=[1] 在第 1 步边界 dump，跑完即退出。
# 想跑长跑做性能/稳定观察，启动时传 MY_ENV_DSV41_STEPS=100（快照仍只取第 1 步）。
export MY_ENV_DSV41_STEPS=${MY_ENV_DSV41_STEPS:-${STEPS:-1}}

# ---- 云道公共环境（9.3 镜像；不起 Ray，Ray 由本脚本按 ModelArts rank 编排） ----
source "$here/env_dsv41_yundao_930.sh"

# env_dsv41_yundao.sh 把 NNODES 写死为 1、拓扑写死为单机 16 卡；恢复云道 rank。
export NNODES=${MA_NUM_HOSTS:-1}
export NODE_RANK=${VC_TASK_INDEX:-0}
if [ "$NNODES" -gt 1 ] && [ -z "$HEAD_HOST" ]; then
  echo "MY_DEBUG_LOG [yundao] no_head nnodes=$NNODES (VC_WORKER_HOSTS unset)" >&2
  exit 2
fi

# env_dsv41_yundao_930.sh 用 3.11.18+psutil 预探测 NIC；探测失败会静默回退到
# enp48s3u1u1（9.3 镜像已知问题，见 env_dsv41_yundao_930.sh 头注 4）。起 Ray 前
# 显式校验，避免 Gloo/HCCL 绑到不存在的网卡后才报错。
if [ -z "${NIC:-}" ] || [ ! -e "/sys/class/net/$NIC" ]; then
  echo "MY_DEBUG_LOG [yundao] bad_nic nic=${NIC:-<empty>} ip=$MY_IP" >&2
  exit 3
fi

cd /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl

# ---- 云道 env 不含 PYTHONPATH，镜像里也没有安装 vllm/verl：显式加 4 个仓库根 ----
# 顺序与基线一致；TND 代码在 refactor/verl（96fa2208）与 refactor/FSDPTurbo（996893b）。
export PYTHONPATH=/efs_rl/m00899630/workspace/dsv41-verl-refactor/vllm:/efs_rl/m00899630/workspace/dsv41-verl-refactor/vllm-ascend:${MY_ENV_DSV41_FSDP_TURBO_OVERLAY:-/efs_rl/m00899630/workspace/dsv41-verl-refactor/FSDPTurbo}:/efs_rl/m00899630/workspace/dsv41-verl-refactor/verl:${PYTHONPATH:-}

# ---- 与 4 机基线完全一致的形状/图/KV/micro-batch ----
export MAX_PROMPT_LEN=2048 MAX_RESPONSE_LEN=6144
export MY_ENV_DSV41_GRAPH_MODE=1
export MY_ENV_DSV41_KV_CACHE_BYTES=${MY_ENV_DSV41_KV_CACHE_BYTES:-1073741824}
export MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES=${MY_ENV_DSV41_CUDAGRAPH_CAPTURE_SIZES:-[1,2,4,8,16,24,32]}

# ---- 4 机拓扑（64 die）；CP=1 是 TND 的硬约束（见头注 3） ----
export NDEVICES_PER_NODE=16
export FSDP_SIZE=64 EP_SIZE=64 EFSDP_SIZE=1
export GEN_TP=8 GEN_DP=8 GEN_EP=64
export CP_SIZE=${MY_ENV_DSV41_CP_SIZE:-1}
if [ "$CP_SIZE" -gt 1 ]; then
  export MY_ENV_DSV41_CP_PAD_MULTIPLE=${MY_ENV_DSV41_CP_PAD_MULTIPLE:-$CP_SIZE}
  export MY_ENV_DSV41_CP_KEEP_TRAIN_MODE=${MY_ENV_DSV41_CP_KEEP_TRAIN_MODE:-1}
  export MY_ENV_DSV41_CP_GATHER_OUTPUT=${MY_ENV_DSV41_CP_GATHER_OUTPUT:-1}
fi

# ---- TND（基线 B 已验证开关） ----
export MY_ENV_DSV41_RL_SFA_LAYOUT=TND
export MY_ENV_DSV41_RL_TND_PAD_MULTIPLE=${MY_ENV_DSV41_RL_TND_PAD_MULTIPLE:-2}
# 1=每个微批打印 packed 布局；默认 0（=基线 B 100 步交付值，避免长跑刷屏/同步 flush）。
# 冒烟时显式打开：MY_ENV_DSV41_STEPS=3 MY_ENV_DSV41_RL_TND_DEBUG=1 bash ...
export MY_ENV_DSV41_RL_TND_DEBUG=${MY_ENV_DSV41_RL_TND_DEBUG:-0}
export MY_ENV_TRAIN_SPARSE_FLASH_ATTN=1
# A2/A3(910) 用 3；A5 才用 0（FSDPTurbo/fsdp_turbo/ops/npu/sparse_attention.py:41-43）
export FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=3
# torch_npu 的 get_device_capability() 默认返回 None；dynamo 的 TMA 探测会与 (9,0) 比较而抛
# TypeError。8.0 < 9.0 ⇒ 不启用 CUDA TMA 分支（Ascend 无 TMA），仅影响编译特性判定。
export TORCH_NPU_DEVICE_CAPABILITY=8.0

# =============================================================================
# [1126 优化+快照] 本臂相对 1125_..._fix_pin_swiglu 的全部差异（其余逐字沿用）
#
# A) 重算粒度：子层 -> 整层（★ 本版唯一改动，也是 rank2 OOM 的定因修复）
#    v1 用子层 plan ["model.layers.{*}.ffn","model.layers.{*}.attn"]，在
#    snapshots/1126_opt_snapshot_v1/oom_20261126-222034-330989 的 rank2 pickle 上
#    OOM（53.647 GiB allocated，只差一笔 80 MiB 请求）。本次 3M trace 全量可归因
#    （unattributed 仅 0.007 GiB），OOM 时刻构成为：
#       参数 shard        16.968 GiB (31.6%)  adapter.py:696 _materialize_parameters
#       mHC fp32 中间量   30.32  GiB (56.5%)  flat_x 10.28 + residual 10.09
#                                            + mixes 6.15 + h_out 2.52 + h_in 1.29
#       其余               6.36  GiB          rms_norm/FSDP/engram/permute...
#    机制：self.mhc_pre(layers.py:413) / self.mhc_post(:414) 与 self.attn(:370)
#    / self.ffn(:372) **平级**，路径是 model.layers.{*}.mhc_pre / .mhc_post。
#    子层 plan 只 checkpoint .ffn/.attn；mHC 在 Block.forward 里直接算、不被
#    checkpoint ⇒ 其 fp32 中间量被 autograd 跨层扣住。块数证据：flat_x 1092 块
#    ≈ 25 层 × 2 次 × 22 tile（S≈2715）；只留当前层应只有 22 块。
#    改回整层 ["model.layers.{*}"]：整层只保留一份 Block 输入
#    ([1,S,4,5120] bf16 ≈ 111 MB/层 × 40 层 ≈ 4.4 GiB)。
#    ⇒ 预期 mHC 保留量 30.3 -> ~4.4 GiB，峰值 53.65 -> ~27 GiB。
#    ★ 修正前提：**"子层比整层省"在本架构上不成立** —— 子层要保留每个子模块的输入
#      边界（attn/ffn/2×mhc_pre/2×mhc_post 共 ~5 份），整层只保留 1 份 Block 输入。
#      1124_rl_..._v2.sh:142 当初用整层是对的。
#    代价：mHC 的 sinkhorn(20 iter) 与 attn/ffn 在反向重算，计算变多；内存受限下值得。
#    逐位等价（重算只重放同样的算子，不改数值）。
#
# B) MoE 分块 + MoE 块内重算（框架自带，勿手写）
#    ep_plan.dispatcher=chunkmoe + moe_num_chunks=4 + chunk_moe_recompute=true
#    - chunkmoe 把 token 切成恰好 4 段，**尾部空段补齐以保证各 EP rank 段数一致**
#      （框架注释原文），并用 _A2AStart/_A2AEnd 成对异步重叠 + 一次批量元数据；
#    - chunk_moe_recompute 在每"一对 chunk"上再打一层 checkpoint，并用
#      set_checkpoint_early_stop(False) 保证反向时各 rank 发同样的集合通信。
#      它与 A) 的 .ffn 重算是**嵌套**关系：外层 .ffn checkpoint 反向时要重放整个 ffn
#      前向（4 个 chunk 的中间量会同时 materialize），内层按 pair 再 checkpoint 才能
#      把重放工作集压到一对 chunk。代价是更多重算。
#    - 注意：这些开关**只在 dispatcher=chunkmoe 下生效**。
#
# C) mHC 序列分块 + fp32 复用（已同步到本机 mhc_eager.py，env 门控）
#    MY_ENV_DSV41_MHC_SEQ_TILE=128：mhc_pre / mhc_post 沿序列维分块。整块
#      [B,S,HC,HC,D] fp32 在 S≈6k 时是 1.9 GiB 单次瞬态，是反向 OOM 的直接触发者。
#    MY_ENV_DSV41_MHC_F32_REUSE=1：mhc_pre 分块循环里复用 flat_x(=xt.flatten(-2).float())
#      取代第二份 xt.float()。CPU 已验证逐位相同（max abs diff = 0.0）。
#    两者都只省显存、不改数值；置 0 即回到历史行为。
#    ★ 1126 rank2 OOM 的定量结论：分块对"被 autograd 保存的张量"是**容量中性**
#      （22 个 tile 的总字节 = 整块），只降低 forward 瞬态峰值；那 30 GiB 的跨层
#      累积只能靠 A) 的整层重算释放。"分块能救 OOM"这个前提不成立。
#    ★ 依赖：FSDPTurbo/fsdp_turbo/ops/mhc/mhc_eager.py 必须是 1126 版（155 行，
#      含 P1/P2/P3）。原文件已备份为 mhc_eager.py.bak_1126p3。
#
# D) 显存快照（本次新增的输出）
#    global_profiler.tool=torch_memory + steps=[1] + +global_profiler.all_ranks=True
#    ⇒ 第 1 步边界上 64 个 rank **全部** dump NPU 分配器快照（pickle）。
#    另显式设 actor_rollout_ref.actor.profiler.{tool,enable,all_ranks}：role 级
#    profiler.yaml 把 all_ranks 硬编码为 False、tool 硬编码为 torch，不完全依赖
#    从 global 继承，故两级都设，确保 64 rank 全采。
#    本版本的正确键路径是 global_profiler.global_tool_config.torch_memory.*
#    （参照 examples/profile/run_qwen2_5_vl_7b_torch_memory.sh:103-108 与
#      docs/perf/verl_profiler_system.md:45-49）；all_ranks 不在 ppo_trainer.yaml 里，
#      故必须用 "+" 前缀新增，否则 Hydra 会因未知键报错。
#    trace_alloc_max_entries 默认 10 万，一个 UA step 的分配事件远超它，环会被覆盖、
#    峰值无法归因，故抬到 3,000,000。
#
# 不变量（勿动，违反即必崩/必挂）：CP=1 是 TND 硬约束；micro_batch 必须 1；
#   save_freq=-1（AdamWSwapSafe 不能 load_state_dict）。
# =============================================================================
# ---- C) mHC ----
export MY_ENV_DSV41_MHC_SEQ_TILE=${MY_ENV_DSV41_MHC_SEQ_TILE:-128}
export MY_ENV_DSV41_MHC_F32_REUSE=${MY_ENV_DSV41_MHC_F32_REUSE:-1}
# ---- B) MoE 分块 ----
export MOE_NUM_CHUNKS=${MOE_NUM_CHUNKS:-4}
export CHUNK_MOE_RECOMPUTE=${CHUNK_MOE_RECOMPUTE:-true}
# ---- D) 快照 ----
export SNAPSHOT_SAVE=${SNAPSHOT_SAVE:-/efs_rl/m00899630/snapshots/1126_opt_snapshot_v2}
export TRACE_ENTRIES=${TRACE_ENTRIES:-3000000}
mkdir -p "$SNAPSHOT_SAVE" 2>/dev/null || true

# ---- 全量模型 + DAPO-17k；KL 与 4 机基线一致（USE_KL=1） ----
export USE_KL=1
export MODEL_PATH=${MODEL_PATH_OVERRIDE:-/efs_rl/weights/DeepSeek-V4.1-Flash-bf16}
export TRAIN_FILE=/efs_rl/m00899630/dsv41/rl_data/dapo_math_17k/dapo-math-17k.parquet
export TEST_FILE=/efs_rl/m00899630/dsv41/rl_data/dapo_math_val_64.parquet
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-DSV41-4node-dapo17k-yundao-tnd}

# ---- 缓存隔离（同基线：多机 64 进程并发编译不能共享同一个目录） ----
export TRITON_CACHE_DIR=/tmp/m00899630_cache/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/m00899630_cache/torchinductor
export TORCH_EXTENSIONS_DIR=$MY_ENV_CACHE_ROOT/torch_extensions/$(hostname)
export VLLM_CACHE_ROOT=$MY_ENV_CACHE_ROOT/vllm/$(hostname)
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT" 2>/dev/null || true

# Ray object store 钉小（训练状态占主机内存；默认 200 GB 太大）
RAY_OBJ_STORE=${RAY_OBJECT_STORE_BYTES:-8000000000}

# ---- 透传参数守卫（"$@" 在入口脚本参数之后生效，以下覆盖会让 TND 必崩/必挂） ----
# 1) AdamWSwapSafe 还不能 load_state_dict，save 出来的 checkpoint 续训必崩 -> save_freq 固定 -1；
# 2) TND 要求 packed 输入：use_remove_padding=False 会让首个 forward 报 packed shape 错；
# 3) TND 每 rank 形状不同：engine 内层 compile=True 复现 autotune 长尾 -> EI0006（基线 B §33）；
# 4) TND 与 kv_allgather(CP) 互斥：>1 会在 fsdp_turbo_config.py:1024 报错。
for _a in "$@"; do
  case "$_a" in
    trainer.save_freq=*|++trainer.save_freq=*)
      case "$_a" in
        trainer.save_freq=-1|++trainer.save_freq=-1) ;;
        *) echo "ERROR: trainer.save_freq must stay -1 with AdamWSwapSafe (got $_a)" >&2; exit 1 ;;
      esac ;;
    *use_remove_padding=False|*use_remove_padding=false)
      echo "ERROR: TND requires actor_rollout_ref.model.use_remove_padding=True (got $_a)" >&2; exit 1 ;;
    *fsdp_config.use_torch_compile=True|*fsdp_config.use_torch_compile=true)
      echo "ERROR: TND requires fsdp_config.use_torch_compile=False (got $_a)" >&2; exit 1 ;;
    *kv_allgather_parallel_size=*)
      case "$_a" in
        *kv_allgather_parallel_size="$CP_SIZE") ;;
        *) echo "ERROR: kv_allgather_parallel_size must equal CP_SIZE=$CP_SIZE (got $_a)" >&2; exit 1 ;;
      esac ;;
  esac
done

# ---- 非 rank0：join 后保持容器存活（云道方式：只有 rank0 跑训练） ----
if [ "$NNODES" -gt 1 ] && [ "$NODE_RANK" -ne 0 ]; then
  echo "MY_DEBUG_LOG [yundao] join rank=$NODE_RANK/$NNODES host=$(hostname) ip=$MY_IP -> $HEAD_HOST:$RAY_PORT"
  # 先清掉上一轮残留的 raylet：否则要么端口冲突返回非 0，要么复用旧 raylet，
  # worker 会继承旧环境（无 CANN overlay / pinned=1 等）。
  ray stop --force >/dev/null 2>&1 || true
  ok=0
  for _ in $(seq 1 60); do
    # 注意：--include-dashboard 只能配 --head；worker 分支传了会 PANIC
    # "`--include-dashboard` should only be specified when starting head node"（ray 2.60）。
    if ray start --address="${HEAD_HOST}:${RAY_PORT}" --node-ip-address="$MY_IP" \
         --disable-usage-stats --object-store-memory="$RAY_OBJ_STORE"; then
      ok=1
      break
    fi
    sleep 5
  done
  [ "$ok" = 1 ] || { echo "MY_DEBUG_LOG [yundao] join_failed head=$HEAD_HOST:$RAY_PORT" >&2; exit 5; }
  # pipefail 下 status 抖动不能把 worker 容器带走（保持 sleep infinity 等 rank0）。
  ray status --address="${HEAD_HOST}:${RAY_PORT}" 2>&1 | tail -6 || true
  echo "MY_DEBUG_LOG [yundao] worker_ready rank=$NODE_RANK/$NNODES"
  sleep infinity
  exit 0
fi

# ---- rank0（含单机裸跑）：起 Ray head，等齐后再跑训练 ----
echo "MY_DEBUG_LOG [yundao] master rank=$NODE_RANK/$NNODES host=$(hostname) ip=$MY_IP nic=$NIC head=$HEAD_HOST nodes=$NNODES fsdp=$FSDP_SIZE ep=$EP_SIZE gen=${GEN_TP}x${GEN_DP} cp=$CP_SIZE kl=$USE_KL steps=$MY_ENV_DSV41_STEPS sleep=${MY_ENV_DSV41_SLEEP_LEVEL} sfa=${MY_ENV_DSV41_RL_SFA_LAYOUT} recompute_plan=whole_layer dispatcher=chunkmoe moe_num_chunks=$MOE_NUM_CHUNKS chunk_moe_recompute=$CHUNK_MOE_RECOMPUTE mhc_seq_tile=$MY_ENV_DSV41_MHC_SEQ_TILE mhc_f32_reuse=$MY_ENV_DSV41_MHC_F32_REUSE snapshot_save=$SNAPSHOT_SAVE trace_entries=$TRACE_ENTRIES all_ranks=1"
for f in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE"; do
  [ -e "$f" ] || { echo "ERROR: missing $f"; exit 1; }
done

# rank0 必须是平台列表首项：否则多机时会出现两个 head（平台按 VC_WORKER_HOSTS 顺序发 rank）。
# 主机名可能同时解析出 IPv6，解析结果不等于 MY_IP 不代表错，这里只告警不退出；
# head 直接用 HEAD_HOST 绑定（与 1110 8 机 driver 日志里的做法逐字一致）。
if [ "$NNODES" -gt 1 ]; then
  _head_addr=$(getent hosts "$HEAD_HOST" 2>/dev/null | awk 'NR==1{print $1}' || true)
  case "$_head_addr" in
    ""|"$MY_IP"|"$HEAD_HOST") ;;
    *) echo "MY_DEBUG_LOG [yundao] head_host_resolve head=$HEAD_HOST(${_head_addr}) my_ip=$MY_IP (continue)" ;;
  esac
fi

_head_bind=${HEAD_HOST:-$MY_IP}
ray stop --force >/dev/null 2>&1 || true
ray start --head --port="$RAY_PORT" --node-ip-address="$_head_bind" \
          --disable-usage-stats --include-dashboard=false --object-store-memory="$RAY_OBJ_STORE"
export RAY_ADDRESS="$_head_bind:$RAY_PORT"

if [ "$NNODES" -gt 1 ]; then
  want=$((NNODES * NDEVICES_PER_NODE))
  got=0
  for _ in $(seq 1 120); do
    got=$(ray status 2>/dev/null | awk '/NPU/{split($1,a,"/"); s+=a[2]} END{print int(s)}') || true
    [ "${got:-0}" -ge "$want" ] && break
    sleep 5
  done
  [ "${got:-0}" -ge "$want" ] || {
    echo "MY_DEBUG_LOG [yundao] cluster_not_ready npu=${got:-0}/$want" >&2
    exit 4
  }
  echo "MY_DEBUG_LOG [yundao] cluster_ready npu=${got}/${want}"
fi
ray status | tail -20

export VERL_LOGGING_LEVEL=INFO
export VLLM_LOGGING_LEVEL=INFO
export PYTHONUNBUFFERED=1

# mb：CP=1 ⇒ DP=64；train_batch_size 8 × rollout.n 8 = 64 条/步 ⇒ 每 rank 1 条。
#   ref 的 infer 默认非动态（use_dynamic_bsz=False），engine/utils.py:125 要求
#   len(data) % mb == 0 ⇒ v1_1 把 ref mb 2→1（v1 失败根因，见头注）。
#   actor 更新：mini_batch_size=8×8=64，64 % dp(64)==0，per-gpu mini/micro 均 1；
#   rollout/actor log_prob：infer mb=1。三条路径都满足每 rank 1 条。
# 注意：CP=1 后单 rank 承载整条样本（≤8192 token），[tokens,vocab] fp32 logits 与
# 重算层输入约为 CP=4 的 4×；长 response 步的 HBM 峰值按冒烟判据监控。
# 启动提速：v1 的 filter 在 rank0 单进程跑了 11:54（1,791,700 行全通过），
#   v1_1 关掉 data.filter_overlong_prompts（下方参数）；本数据集无需过滤。
#   若改 TRAIN_FILE，先离线核对 prompt 长度，或重新打开 filter 并调大 workers。
#   val 同样不再过滤；本脚本 test_freq=-1 / val_before_train=False，若启用验证需重新核对。
# TND 相关覆盖（相对基线 A 新增/删除）：
#   - use_remove_padding=True：TND 要求 packed [1,total]（基线 A 入口脚本默认 False）；
#   - actor/ref fsdp_config.use_torch_compile=False：内层键才生效（§33）；
#   - 不再给 ref 设 kv_allgather_parallel_size=4：TND 要求为 1（默认即 1）。
_CP_ARGS=()
if [ "$CP_SIZE" -gt 1 ]; then
  _CP_ARGS=(
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.data.sfa_layout=TND
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.data.sfa_layout=TND
    ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.kv_allgather_parallel_size=${CP_SIZE}
    ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.kv_allgather_parallel_size=${CP_SIZE}
  )
  echo "MY_DEBUG_LOG [cpbase] cp=$CP_SIZE pad=$MY_ENV_DSV41_CP_PAD_MULTIPLE keep_train=$MY_ENV_DSV41_CP_KEEP_TRAIN_MODE gather=$MY_ENV_DSV41_CP_GATHER_OUTPUT overlay=${MY_ENV_DSV41_FSDP_TURBO_OVERLAY:-refactor}" >&2
fi

exec bash examples/grpo_trainer/run_deepseek_v41_top64_grpo_fsdp_turbo_npu.sh \
  actor_rollout_ref.model.use_remove_padding=True \
  data.filter_overlong_prompts=False \
  trainer.total_training_steps="${MY_ENV_DSV41_STEPS}" \
  '++actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=["model.layers.{*}"]' \
  ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=chunkmoe \
  ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.moe_num_chunks=${MOE_NUM_CHUNKS} \
  ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.chunk_moe_recompute=${CHUNK_MOE_RECOMPUTE} \
  ++actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  ++actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  ++actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  ++actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  ++actor_rollout_ref.ref.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.optim.optimizer_impl=verl.utils.dsv41_swap_optim \
  actor_rollout_ref.actor.optim.optimizer=AdamWSwapSafe \
  trainer.save_freq=-1 \
  trainer.v1.trainer_mode=colocate_async \
  trainer.v1.colocate_async.num_warmup_batches=1 \
  actor_rollout_ref.rollout.disable_log_stats=False \
  global_profiler.tool=torch_memory \
  'global_profiler.steps=[1]' \
  global_profiler.profile_continuous_steps=False \
  global_profiler.save_path="${SNAPSHOT_SAVE}" \
  +global_profiler.all_ranks=True \
  global_profiler.global_tool_config.torch_memory.trace_alloc_max_entries=${TRACE_ENTRIES} \
  global_profiler.global_tool_config.torch_memory.stack_depth=32 \
  global_profiler.global_tool_config.torch_memory.memory_snapshot_num_steps=1 \
  actor_rollout_ref.actor.profiler.tool=torch_memory \
  actor_rollout_ref.actor.profiler.enable=True \
  actor_rollout_ref.actor.profiler.all_ranks=True \
  ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16 \
  "${_CP_ARGS[@]}" \
  "$@"
