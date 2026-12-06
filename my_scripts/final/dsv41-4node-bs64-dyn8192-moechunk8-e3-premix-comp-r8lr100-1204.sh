#!/usr/bin/env bash
# =============================================================================
# 唯一任务名：dsv41-4node-bs64-dyn8192-moechunk8-e3-premix-comp-r8lr100-1204
#
#   r3 重提（12-04 16:1x）：r2 于 15:26:25 在首个 FSDP 前向 compute_log_prob 崩
#   （RuntimeError: Error building extension 'mhc_pre_sinkhorn_premix'，48 处 ACL 头缺类型）。
#   根因已定位并修复（见安装块 [1204 修复]）：pip 后向 acl_shim 的 acl_base.h 追加
#   aclmdlRITask/aclrtCntNotify 两个 typedef；login 节点最小复现：修前 48 err → 修后 0 err。
#   其余与 r2 逐字一致（仅任务名/SNAPSHOT_SAVE/EXPERIMENT_NAME 换 r3）。
#
#   r4 重提（12-04 16:1x）：r3 于 16:05 提交后 **3 分钟 code=11 零日志**（容器层启动失败，
#   与 r2 同指纹；安装块/补丁均未执行——logs 目录无任何 premix-comp-r3 文件）。同时段提交的
#   lr100-r4 正常起跑（16:08:49 日志在长）⇒ 平台间歇性坏节点，非本臂配置。逐字重提 r4。
#
#   r5 重提（12-04 16:2x）：r4 亦 **3 分钟 code=11 零日志**（create 16:15:21 / start 16:15:41 /
#   止 16:18:37；logs 无 premix-comp-r4 文件，补丁未执行）。与成功的 lr100-r4 对比 version_info：
#   唯一差异是 queueTime——lr100-r4 排队 2:57（等到干净节点）、premix r4 只排 0:20（立刻拿刚
#   释放的节点）⇒ 坏节点=刚回收未清理干净的节点。逐字重提 r5。
#
#   r6 重提（12-04 16:3x）：r5 亦 code=11 dur 3:10 **零日志**（queueTime 仅 0:19，
#   补丁未执行）。queueTime 非充分判别（M1 r2 曾排队 2:07 仍零日志失败）；本质=平台坏节点
#   窗口（15:18 起 7 次失败/3 次成功），只能重试直到落到干净节点组。逐字重提 r6。
#
#   r7 重提（12-04 17:5x，用户指令）：r6 于 16:38 起、17:26:53 首前向失败——
#     ① JIT 编译已成功（[1/2] c++ → [2/2] -shared 完成，0 处 "Error building extension"），
#        acl_shim acl_base.h 补丁验证通过；
#     ② 新失败点：32 个 rank 全报 RuntimeError: aclnnMhcPreSinkhornPremix or ...GetWorkspaceSize
#        not in libopapi.so, or libopapi.so, or libopapi_transformer.so not found。
#        根因（whl common/aclnn_common.h:GetOpApiFuncAddr）：aclnn 符号只从
#        ① ASCEND_CUSTOM_OPP_PATH 各目录 + /op_api/lib/libcust_opapi.so
#        ② LD_LIBRARY_PATH 各目录 + /libcust_opapi.so → ③ 裸 libcust_opapi.so
#        ④ libopapi_transformer.so → ⑤ libopapi.so 中查找；原脚本两者都没覆盖 vendor 目录
#        （.run 只把库装到 $ASCEND_OPP_PATH/vendors/<v>/op_api/lib/，未注册到搜索路径）。
#   r7 增量（相对 r6）：
#     ① ASCEND_CUSTOM_OPP_PATH = 3 个 vendor 根（custom_exp/custom_li/custom_transformer）；
#        各自 op_api/lib 追加进 LD_LIBRARY_PATH；
#     ② 安装守卫后 nm -D 预检 aclnnMhcPreSinkhornPremix（缺失 exit 38，避免再浪费 48 min 冷启动）；
#     ③ 用户指令追加 MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1（H1；此前 premix 线从未设过，r2-r6 全 0）。
#   其余与 r6 逐字一致（仅任务名/SNAPSHOT_SAVE/EXPERIMENT_NAME 换 r7）。
#
#   r8 重提（12-04 18:1x，用户授权）：r7 于 18:03 提交后 ~18:06 起容器、3 分钟 code=11
#   零日志（logs 无 premix-comp-r7 文件，安装块一行未执行）——与 premix r3/r4/r5、
#   h1share r1/r2/r3 完全同指纹：平台坏节点窗口（15:18 起累计 9 次）。r7 的修复未被
#   执行、失败与修复无关。逐字重提 r8（仅任务名/SNAPSHOT_SAVE/EXPERIMENT_NAME 换 r8）。
#   注：r8 是 skill desc 改为【可杀】+工号后的首个提交。
#
#   r8lr100 长跑（12-04 20:5x，用户指令"提交r8一个100step长跑"）：r8-5（87cf3dfd）已完成
#   3/3 步（s1 1738.2s/2.06ms·tok^-1、s2 659.7s/0.47、s3 753.0s/0.57；s3 分解 gen=282
#   old=44 ref=170 ua=219 uw=37），premix/compressor 融合全部生效且 0 失败。本臂=r8 配置**逐字**
#   不变，仅把 3 步探针扩为 100 步长跑（任务名/SNAPSHOT_SAVE/EXPERIMENT_NAME/STEPS 四处换 r8lr100）。
#
# 目的（用户 12-04 14:1x 指令）：用 /efs_rl/m00899630/workspace/dsv41-verl-refactor/ops
#   新算子包，在已验最优组合（E3 + swiglu/rope/mhc_post 三件套 + actor 10240）上
#   **开启更多融合算子**：
#     ① mHC premix 全融合：MY_ENV_DSV41_OPS_BACKEND 增 {"mhc_pre_sinkhorn_premix":"ascendc"}
#        —— ops 包 cann-ops-transformer-custom_exp（vendor custom_exp_transformer，910_93）
#        提供 aclnn_mhc_pre_sinkhorn_premix(+_backward)；云道树 mhc_ascendc.py 的四算子
#        加载器（:36-86）原生支持 premix 路径（tile 重算 sequence_tile_size=2048）。
#     ② fused compressor：MY_ENV_TRAIN_FUSED_COMPRESSOR=1
#        —— ops 包 compressor_grad_A3_910_93_cann920（vendor custom_transformer，910_93）
#        补上此前缺的 aclnn_compressor_grad 内核（单 die 曾证：fwd 正常、bwd 必崩 EZ1009，
#        根因 ascend910_93 kernel config 无 compressor_grad）；适配器
#        compressor/compressor_ascendc.py 走 cann_ops_transformer.ops.compressor 自动微分。
#   附带安装（不启用）：cann_ops_transformer_custom_li（lightning_indexer_v2 + sparse_
#        lightning_indexer，vendor custom_li_transformer）——**本臂不设
#        MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER**：云道树 _get_candidate_ops 硬要求
#        lightning_indexer_candidate 符号，而该包未导出（灵枢树的 candidate 重载补丁不在
#        云道树）；启用必在首前向 RuntimeError，留待适配器补丁后再单臂验证。
#
# 安装口径（用户 14:1x 提供，四节点容器各自本地安装，容器文件系统临时）：
#   source /usr/local/Ascend/cann/set_env.sh   # 必须有 ASCEND_OPP_PATH
#   bash <pkg>.run -q                           # 静默安装 ascendc 内核到 opp/vendors
#   pip install <whl>                           # python 包装镜像 python（3.11.18 site-packages）
#   守卫：3 个 vendor 的 libcust_opapi.so + 两个 whl 的 find_spec，缺一即早退（exit 31-36）。
#
# 判据：① 安装守卫全过（vendor 就位）+ nm 预检通过（exit 38 即符号缺，立即报）；
#      ② premix 四算子与 compressor 均在 torch.ops.cann_ops_transformer 解析成功
#      （无 ModuleNotFoundError 回退 eager 的告警）；③ 3 步无 OOM；④ 无 aclnn/EZ/ascendc 运行错误；
#      ⑤ 数值 entropy/pearson/KL 与最优组合臂（0.5865-0.7698 / ≥0.9989 / ~1.3e-3）同量级；
#      ⑥ 步时按 token vs 最优组合臂 step2/3（675.0/683.4 µs/token）：premix 应压 UA、
#      compressor 融 fwd+bwd，方向应为不劣化。若失败：按日志 traceback 定位是 premix
#      还是 compressor，再拆单变量臂。
#
# 环境变量（规则 1.9：全部在本脚本内设定并说明）：
#   MOE_NUM_CHUNKS=8                —— E3 基座（chunk moe=8，bs64 可行性关键）。
#   MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1 —— 已验三件套①（cann_ops_nn.clipped_swiglu）。
#   MY_ENV_TRAIN_TRITON_INPLACE_ROPE=1  —— 已验三件套②（npu_rotary_mul 写回，逐位一致）。
#   MY_ENV_DSV41_OPS_BACKEND='{"mhc_post":"ascendc","mhc_pre_sinkhorn_premix":"ascendc"}'
#       作用：已验三件套③ + 本臂新增 premix 全融合（默认 impl:1296 两项均钉 eager）。
#   MY_ENV_TRAIN_FUSED_COMPRESSOR=1 —— 本臂新增：融合 compressor（含 grad）。
#   MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1 —— r7 新增（用户指令）：H1，actor 复用 ref 已建
#       frozen engram 表 storage（注册表 key 覆盖实现类/层号/行数/维度/dtype/EP/pin，
#       不命中自动回退旧行为）；预期训练侧锁页 −5.7 GiB/rank。
#   ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH —— r7 新增：3 个 vendor 根与各自 op_api/lib，
#       供 JIT 扩展的 aclnn 加载器定位 libcust_opapi.so。
#   MY_ENV_DSV41_RL_TND_DEBUG=1     —— 逐 micro-batch 打印 [1120 RL TND]。
#   MY_ENV_DSV41_STEPS=100          —— 100 步长跑（r8 已验证 3 步，本臂只扩步数）。
#   VERL_DSV41_MAX_BATCH_SIZE=8     —— Engram/compressor 状态缓存容量（E1/E3 同款）。
#   SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1204_e3_premix_comp_r8lr100_moechunk8_dyn8192_bs64
#   EXPERIMENT_NAME                 —— 默认 DSV41-4node-bs64-e3-premix-comp-r8lr100-1204。
#   TMPDIR=/var/tmp/m00899630_opinstall（安装用；本机盘，避免 NFS 竞争）。
#   注：pip 后 site-packages 改动对 ray worker 自动生效（同一 python）。
#   其余与最优组合臂逐字一致（actor 10240 / ref 8192 / roll 8192）。
# =============================================================================
set -eo pipefail

# ---- 算子包安装（每容器一次；用户口径）----
source /usr/local/Ascend/cann/set_env.sh
OPS=/efs_rl/m00899630/workspace/dsv41-verl-refactor/ops
export TMPDIR=/var/tmp/m00899630_opinstall
mkdir -p "$TMPDIR"
cd "$OPS"
bash cann-ops-transformer-custom_exp_linux-aarch64.run -q || { echo "ERROR: custom_exp run 安装失败" >&2; exit 31; }
bash cann-ops-transformer-custom_li_linux-aarch64.run -q || { echo "ERROR: custom_li run 安装失败" >&2; exit 32; }
bash compressor_grad_A3_910_93_cann920.run -q || { echo "ERROR: compressor_grad run 安装失败" >&2; exit 33; }
python3 -m pip install --no-index --no-deps -q \
  cann_ops_transformer_custom-1.0.0-py3-none-any.whl \
  cann_ops_transformer_custom_li-1.0.0-py3-none-any.whl || { echo "ERROR: whl 安装失败" >&2; exit 34; }
for v in custom_exp_transformer custom_li_transformer custom_transformer; do
  [ -f "$ASCEND_OPP_PATH/vendors/$v/op_api/lib/libcust_opapi.so" ] || {
    echo "ERROR: vendor $v 未安装（$ASCEND_OPP_PATH/vendors/$v）" >&2; exit 35; }
done
python3 -c "import importlib.util as u; assert u.find_spec('cann_ops_transformer_custom'), 'custom whl 缺'; assert u.find_spec('cann_ops_transformer_custom_li'), 'li whl 缺'" \
  || { echo "ERROR: whl find_spec 失败" >&2; exit 36; }
echo "MY_DEBUG_LOG [1204 premix-comp r8lr100] ops installed: vendors=$(ls "$ASCEND_OPP_PATH/vendors" | tr '\n' ' ') opp=$ASCEND_OPP_PATH" >&2

# ---- [1204 r7 修复②] aclnn 运行时符号定位：vendor op_api/lib 必须在搜索路径内 ----
# r6 实测失败：JIT 编译成功后，首前向 32 rank 全报
#   RuntimeError: aclnnMhcPreSinkhornPremix ... not in libopapi.so, or libopapi.so,
#   or libopapi_transformer.so not found
# 根因：whl common/aclnn_common.h 的 GetOpApiFuncAddr 仅在以下位置查找 aclnn 符号：
#   ① ASCEND_CUSTOM_OPP_PATH 各目录 + "/op_api/lib/libcust_opapi.so"
#   ② LD_LIBRARY_PATH 各目录 + "/libcust_opapi.so"
#   ③ 裸 dlopen("libcust_opapi.so") ④ libopapi_transformer.so ⑤ libopapi.so
# 原脚本无 ①②（vendor 库只落在 $ASCEND_OPP_PATH/vendors/<v>/op_api/lib/），故找不到。
# 修法：3 个 vendor 根拼进 ASCEND_CUSTOM_OPP_PATH；各自 op_api/lib 追加进 LD_LIBRARY_PATH。
VENDORS=""
VENDOR_LIBS=""
for v in custom_exp_transformer custom_li_transformer custom_transformer; do
  VENDORS=${VENDORS:+$VENDORS:}$ASCEND_OPP_PATH/vendors/$v
  VENDOR_LIBS=${VENDOR_LIBS:+$VENDOR_LIBS:}$ASCEND_OPP_PATH/vendors/$v/op_api/lib
done
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}$VENDORS
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$VENDOR_LIBS

# ---- [1204 r7 预检] custom_exp vendor 库必须真导出 premix 的 aclnn 符号 ----
# nm 预检：缺失即 exit 38（约 3 分钟即报，避免 48 min 冷启动后才失败）。
PRE_LIB=$ASCEND_OPP_PATH/vendors/custom_exp_transformer/op_api/lib/libcust_opapi.so
nm -D "$PRE_LIB" 2>/dev/null | grep -q 'aclnnMhcPreSinkhornPremix' || {
  echo "ERROR: $PRE_LIB 未导出 aclnnMhcPreSinkhornPremix（nm 预检失败）" >&2; exit 38; }
echo "MY_DEBUG_LOG [1204 premix-comp r8lr100] aclnn preflight OK: aclnnMhcPreSinkhornPremix in $PRE_LIB" >&2

# ---- [1204 修复] premix JIT 编译：acl_shim 的 acl_base.h 缺 aclmdlRITask/aclrtCntNotify ----
# 根因（login 节点最小复现：修前 48 err → 修后 0 err）= include guard 与相对路径的交互：
#   ① aclnn_common.h 先 include <acl/acl_base.h>，命中本包 common/acl_shim（builder.py 把它置于
#      include 列表首位，用于屏蔽 torch_npu 旧 base，保证 ACL_FLOAT8_* 等新枚举可见）；
#   ② 随后 include torch_npu 的 OpAdapter.h → AclInterface.h 以**硬编码相对路径**
#      "third_party/acl/inc/acl/acl_rt.h" 引入 torch_npu 自带 acl_rt.h（绕不过去）；
#   ③ 该 acl_rt.h 中 aclmdlRITaskGetParams(aclmdlRITask,...) / aclrtCntNotify* 声明的两个句柄
#      类型只在 acl_base_rt.h:47/51 定义；shim 目录既无 acl_base_rt.h、shim 的 acl_base.h 也不
#      include 它，而 torch_npu 自己的 acl_base.h 已被 shim 的 include guard 屏蔽
#      ⇒ aclmdlRITask/aclrtCntNotify 未声明，级联 48 处 error。
# 修法：pip 安装后向 shim 的 acl_base.h 追加两个 typedef（与 CANN 9.3.0-beta.1 acl_base_rt.h
#   同义，C++ 重复 typedef 合法；幂等，追加失败则 exit 37）。
SITE=$(python3 -c "import site;print(site.getsitepackages()[0])")
SHIM=$SITE/cann_ops_transformer_custom/common/acl_shim/acl/acl_base.h
if ! grep -q 'ACL_BASE_RT_TYPEDEF_SHIM_1204' "$SHIM" 2>/dev/null; then
  cat >> "$SHIM" <<'PATCH1204'

/* [1204 fix] 补齐 acl_base_rt.h 中的两个句柄 typedef；torch_npu 自带 acl_rt.h 的
 * aclmdlRITaskGetParams / aclrtCntNotify* 声明需要它们（与 CANN 9.3.0-beta.1
 * acl/acl_base_rt.h:47/51 同义；C++ 下重复 typedef 合法）。 */
#ifndef ACL_BASE_RT_TYPEDEF_SHIM_1204
#define ACL_BASE_RT_TYPEDEF_SHIM_1204
typedef void *aclmdlRITask;
typedef void *aclrtCntNotify;
#endif
PATCH1204
fi
grep -q 'ACL_BASE_RT_TYPEDEF_SHIM_1204' "$SHIM" 2>/dev/null || {
  echo "ERROR: acl_shim acl_base.h 补丁失败（$SHIM）" >&2; exit 37; }
echo "MY_DEBUG_LOG [1204 premix-comp r8lr100] acl_shim patched: $SHIM" >&2

# ---- 基座与开关 ----
export MOE_NUM_CHUNKS=8
export MY_ENV_DSV41_RL_TND_DEBUG=1
export MY_ENV_DSV41_STEPS=100
export VERL_DSV41_MAX_BATCH_SIZE=8
export SNAPSHOT_SAVE=/efs_rl/m00899630/snapshots/1204_e3_premix_comp_r8lr100_moechunk8_dyn8192_bs64
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-DSV41-4node-bs64-e3-premix-comp-r8lr100-1204}

# ---- 融合算子：已验三件套 + 新增 premix + compressor ----
export MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=1
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=1
export MY_ENV_DSV41_OPS_BACKEND='{"mhc_post":"ascendc","mhc_pre_sinkhorn_premix":"ascendc"}'
export MY_ENV_TRAIN_FUSED_COMPRESSOR=1

# ---- H1（r7 用户指令）：engram 表 actor/ref 共享同一份 frozen storage ----
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1

# ---- 静态守卫（缺落点就早退，避免静默无效）----
R=/efs_rl/m00899630/workspace/dsv41-verl-refactor
V=$R/verl/verl/workers/engine/fsdp/fsdp_turbo_dsv41_impl.py
E=$R/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py
grep -q 'MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU' "$V" 2>/dev/null || {
  echo "ERROR: impl.py 缺 clipped_swiglu 开关" >&2; exit 21; }
grep -q 'MY_ENV_TRAIN_TRITON_INPLACE_ROPE' "$V" 2>/dev/null || {
  echo "ERROR: impl.py 缺 rope 开关" >&2; exit 22; }
grep -q 'MY_ENV_TRAIN_FUSED_COMPRESSOR' "$V" 2>/dev/null || {
  echo "ERROR: impl.py 缺 fused_compressor 开关" >&2; exit 23; }
grep -q '@register_op("mhc_pre_sinkhorn_premix", "ascendc"' "$R/FSDPTurbo/fsdp_turbo/ops/mhc/mhc_ascendc.py" 2>/dev/null || {
  echo "ERROR: mhc_ascendc.py 缺 premix ascendc 注册" >&2; exit 24; }
grep -q '@register_op("fused_compressor", "ascendc"' "$R/FSDPTurbo/fsdp_turbo/ops/compressor/compressor_ascendc.py" 2>/dev/null || {
  echo "ERROR: compressor_ascendc.py 缺 fused_compressor 注册" >&2; exit 25; }
grep -q 'MY_ENV_DSV41_ENGRAM_SHARE_MODEL' "$E" 2>/dev/null || {
  echo "ERROR: host_offload_engram.py 缺 SHARE_MODEL 开关（H1 会静默无效）" >&2; exit 26; }
grep -q '_SHARED_ENGRAM_TABLES' "$E" 2>/dev/null || {
  echo "ERROR: host_offload_engram.py 缺共享注册表实现" >&2; exit 27; }

echo "MY_DEBUG_LOG [1204 premix-comp r8lr100] swiglu=1 rope=1 mhc_post=1 premix=1 compressor=1 share=1 moechunk=8 dyn=actor10240/ref8192/roll8192 steps=$MY_ENV_DSV41_STEPS bsz=64" >&2

exec bash /efs_rl/m00899630/workspace/dsv41-verl-refactor/verl/my_scripts/final/1128_1126_dsv41_4node_dapo17k_yundao_engrambuf_v2_64_graph128_more.sh \
  ++actor_rollout_ref.actor.use_dynamic_bsz=True \
  ++actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
  ++actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 \
  ++actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  ++actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
