# DeepSeek-V4.1-Flash 八机异步共卡启动说明

[启动脚本](./run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh) 用于复现 r184 的三步 GRPO 吞吐配置。训练和推理轮流使用同一批设备。每步 512 道题，每题生成 8 条回答，额外预发上限为 48 道题。首步包括预热，以第 2、3 步合计回答 token 数除以两步总秒数和 64 张物理卡来计算端到端吞吐。

## 运行条件

- 8 台 A3 机器，每台 8 张物理卡、16 个逻辑设备，设备编号 0 到 15。每台需要相同的模型、输入、代码路径、可写共享目录和互通的 Ray、HCCL 网络。r184 使用每机 512 GiB 的独立共享内存挂载，实际占用取决于负载。预先确认设备空闲及主机可用内存。
- 使用同一份 `dsv41-perf.tar` 镜像，加载 CANN 9.3.0 环境，确认 Python 3.11、PyTorch 2.10.0、torch_npu、Ray 和 Ascend 自定义算子可用。脚本负责配置并启动服务，镜像部署和挂载由运行环境提供。
- 将下表四个仓库的配套改动放在同一级目录。表中列出本次适配所基于的提交，运行时各仓均需要包含本次源码改动。脚本从 `DSV41_RUNTIME` 读取代码，从 `DSV41_INPUTS` 读取输入。引擎输出经内网 TCP 传送，摘要只用于检出传输损坏。请使用隔离的可信网络和仅作业用户可写的共享目录。

| 仓库 | 目标分支 | 基线 |
|---|---|---|
| [verl](https://github.com/menjiantong/verl) | `pr/dsv41-fsdp-turbo-cp-tnd-1208-r2` | `ad41dbe426cb` |
| [FSDPTurbo](https://gitcode.com/menjiantong/FSDPTurbo) | `review_fix/dsv41-pr-1208` | `4fb70ffe4499` |
| [vLLM](https://github.com/menjiantong/vllm) | `from_a98247a_1030` | `fd46ca5adaee` |
| [vLLM Ascend](https://github.com/menjiantong/vllm-ascend) | `from_9a38d36_1030` | `da1e09cc9c2d` |

默认以当前 verl 仓库的父目录为工作目录，文件布局如下。

```text
工作目录/
├── verl/examples/ascend_extras/grpo_trainer/
│   ├── run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh
│   ├── validate_dsv41_tp1.py
│   └── DeepSeek-V4.1-Flash八机异步共卡启动说明.md
├── FSDPTurbo/
├── vllm/                    # 含构建时生成的版本文件
├── vllm-ascend/             # 含与镜像匹配的已编译插件、内核和自定义算子
├── tq/transfer_queue/       # 可选的本地 TransferQueue 源码
├── local-packages/          # transformers 5.21.0、tokenizers 0.23.3 和包元数据
└── inputs/
    ├── paired.parquet
    ├── dapo_math_val_64.parquet
    ├── tokenizer/
    └── layout.json           # 40 层，每层 384 个专家的排列
```

在同一镜像中按各仓说明完成构建，保留 vLLM 的 `_version.py` 和插件目录中的 `_build_info.py`、`_version.py`、`vllm_ascend_C*.so`、`lib/`、`_cann_ops_custom/vendors/`。四仓不包含编译产物、模型、样本或专家布局。r184 使用基于 TransferQueue 0.1.12.dev0 的本地版本，其中包含 RPC 校验与重试。脚本优先加载 `tq/`，缺省使用镜像中的包。使用镜像原版时，额外的队列校验和重试不生效。混用队列版本会导致通信失败。

可用 `MODEL_PATH`、`TOKENIZER_PATH`、`TRAIN_FILE`、`TEST_FILE`、`VERL_DSV41_EP_LAYOUT` 分别覆盖默认路径。默认模型为 `/mnt/share/weight/DeepSeek-V4.1-Flash-bf16`。保持分词模板一致，训练集至少准备 1,584 条可用问题，以覆盖三步和最后的额外派发。示例中的共享目录和八个 IPv4 地址需替换为实际分配。所有机器使用同一个全新 `RUN_DIR`。

## 启动

在每台机器的同一镜像环境内设置下列变量。主节点排在首位，脚本根据本机地址确定序号和网络接口。主节点上用于 `run` 的新终端也要设置这些变量。

```bash
export WORK_ROOT=/mnt/share/dsv41-8n-async
export DSV41_RUNTIME="$WORK_ROOT" DSV41_INPUTS="$WORK_ROOT/inputs"
export RUN_DIR="$WORK_ROOT/runs/async-4096-001"
export VC_WORKER_HOSTS=192.0.2.11,192.0.2.12,192.0.2.13,192.0.2.14,192.0.2.15,192.0.2.16,192.0.2.17
export RAY_PORT=6481
export RUNNER="$WORK_ROOT/verl/examples/ascend_extras/grpo_trainer/run_deepseek_v4_1_flash_8n_colocate_async_fsdp_turbo.sh"
source /usr/local/Ascend/9.3.0/cann-9.3.0/set_env.sh
```

1. **主节点校验一次。** 以下命令只做配置与文件校验，写入 `resolved.yaml`、`carry-groups` 和 `ready.sha256`。已有目录会被拒绝，便于保留原始证据。

   ```bash
   bash "$RUNNER" check
   ```

2. **八台机器各启动一个节点。** 先在主节点执行，再在其余七台执行。每条命令保持前台运行。主节点创建本次 Ray 的认证文件，避免将该文件放进仓库或日志包。

   ```bash
   bash "$RUNNER" node
   ```

3. **主节点另开终端提交一次训练。** 脚本检查输入与配置指纹，重新解析配置并比对，最多等待 540 秒使八台指定机器及 128 个可用 NPU 注册。输出写到共享目录的 `driver.log`。

   ```bash
   bash "$RUNNER" run
   ```

4. **检查日志并释放资源。** 从 `driver.log` 核对三步数据、暂停数、版本跨度和耗时。训练退出后，在专属作业环境中结束本次的八个前台 `node` 进程，确认 Ray 和 NPU 已释放。脚本不会执行全局 `ray stop` 或终止其他作业。

   ```bash
   grep -E 'DSV41_LIMITED_DISPATCH|DSV41_REF_FIRST|timing_s/step:|timing_s/update_actor:' "$RUN_DIR/driver.log"
   ```

## 配置核对

| 项目 | r184 取值 |
|---|---|
| 训练模式 | `trainer.use_v1=true`，`trainer.v1.trainer_mode=colocate_async`，`watermark_batches=1`，三步，无验证或保存 |
| 批量 | GBS 4096，`train_batch_size=ppo_mini_batch_size=512`，`rollout.n=8`，平均每个 rank 32 条回答 |
| 训练切分 | TP 1、FSDP 128、EP 128、expert FSDP 1、EDP 8，Actor 使用 ChunkMoE 8 块，Ref 使用 all-to-all |
| 精度 | Actor 主参数与归约 FP32，计算参数 BF16，Ref 与推理 BF16 |
| 训练优化 | NUMA 自动绑核，Actor / Old 按布局重排专家，先 Ref 后 Old，Ref 缓存 20 层，TND，动态分批每个逻辑设备 8192 token |
| 卸载 | Actor 的 FSDP 参数和优化器卸载开关关闭，优化器用 AdamWSwap。Ref 开启参数卸载，Engram 使用主机内存，推理 `engram_config.cpu_offload=true` |
| 推理 | vLLM，TP 1、DP 128、EP 128，原生 DP 均衡，KV 每逻辑设备 2 GiB，分块预填开启，前缀缓存关闭 |
| 调度 | `max_num_batched_tokens=3072`，`max_num_seqs=256`，输入 2048、回答 6144、总长 8192，保留 EOS |
| 图 | `FULL_DECODE_ONLY`，桶 1、2、3、4、6、8、10、12、14、16、20、24、32、48 |
| 跨步派发 | `trainer.v1.colocate_async.carry_groups=48`，按问题组计，和图桶大小相互独立。脚本将取值写入 `$RUN_DIR/carry-groups` 供复核 |

Actor 精度在解析后的 YAML 中对应以下字段。

```text
actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
actor_rollout_ref.actor.fsdp_config.turbo_config.model.torch_dtype=fp32
actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32
actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16
```

## 如何解读结果

r184 第一步先发 512 组，空位够用后再发 48 组。第 2、3 步各带入 48 组，先补 464 组，再预发 48 组。待消费问题最多 560 组，活跃回答上限 4096 条，每步仍取 512 个完整问题组。切换训练时会释放 KV，未完成的回答恢复时仍需重算已有前缀。限制派发能减少这部分工作。

历史 r184 第 2、3 步共 16,213,107 个入训回答 token，用时 2,596.97 秒，折合 **97.55 tok/s/物理卡**。这是旧基线的实验成绩。本次适配使用目标分支的 `AdamWSwap` 和 `single_turn_agent`，并显式设置 `FSDP_TURBO_ENGRAM_SHARE_MODEL=1` 和 `FSDP_TURBO_SWAP_HOST_PINNED=0`。离线检查覆盖解析后的配置。新基线仍需八机复测吞吐和精度。

同两步共有 8,192 条回答，其中 606 条全部由上一版策略生成，162 条跨版本续写。合计 9.375% 涉及旧权重，最长落后一步。若训练要求全部使用当步权重，需要单独评估此策略。三步数据无法验证长期奖励收敛。
