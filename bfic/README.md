# BFIC 实现

BFIC（Blockwise Functional-Innovation Codebook）的训练包，用于 OPT‑1.3B 上的同步联邦全参数零阶微调。文件夹内 11 个文件与产出 [2026-12-10 五任务结果](../results/opt-glue/2026-12-10-bfic-500b4/README.md) 的运行包字节级一致，`SHA256SUMS` 可校验。

方法描述、超参与复现步骤见 [docs/bfic.md](../docs/bfic.md)。

## 模块

| 文件 | 作用 |
| --- | --- |
| `bfic_config.py` | 协议常量、五任务数据哈希、句对提示格式、BFIC 超参、各 RNG 流标签；`build_config(task)` 在返回前断言协议与数据哈希，不一致即抛错 |
| `bfic_rng.py` | 计数器寻址稀疏方向。全部随机元由与完整探测同一次 `tl.randn(seed, global_flat_index)` 产生，候选块的稀疏重建与完整方向按位相同，不另开随机流 |
| `bfic_features.py` | 块布局、激活缓存与逐块功能响应特征 `phi_l(seed)`；特征只用上一本地步两次扰动前向压缩得到的中心激活 |
| `bfic_state.py` | 每客户端密码本、增广 Bayesian/Kalman 状态、带遗忘的岭回归（RLS）预测器；只存种子、64 维特征、系数与不超过 66×66 的小矩阵 |
| `bfic_model.py` | 训练器。每本地步一次双侧合并探测，`BFICModel` 持有客户端状态与服务端聚合 |
| `bfic_entry.py` | 正式入口 `bfic_entry.py <root> <task> <arm> <seed>`，逐轮写 SQLite 并落 `diagnostics.jsonl` |
| `bfic_report.py` | 汇总各 run 的 CSV/JSON 交付表 |
| `bfic_multitask_preflight.py` | 真实模型单轮预检，只写临时目录与 stdout，不产出正式结果 |
| `bfic_tests.py` | A–H 自检，CPU 小模型 |
| `bfic_500b4_run.sh` | 单组运行包装：校验和、断点跳过、末轮验证 |
| `bfic_500b4_queue.sh` | 单机串行队列，读 `SKIP_GROUPS` 跳过已完成组 |

## 严格不变量

以下六条在 `bfic_tests.py` 里有对应断言，任何一条被破坏都会让该臂的数字失去可比性：

1. 每本地步恰好 2 次完整模型前向，普通步、审计步、随机步都一样，没有额外的无扰动前向。
2. 候选打分不产生模型前向——100 个候选全部走功能草图，特征来自上一步已缓存的两个扰动前向。
3. 正负两侧使用同一 batch、同一合并方向 `q_t`。
4. 更新参数前把中心权重按位精确恢复（`probe_restore = exact_fp32`）。
5. 全程无 `backward()`、无 autograd 图、无参数冻结、无 LoRA；`task.flat` 上全部 1,315,758,080 个参数都被完整合并方向扰动。
6. 上传的是每客户端净增量，服务端按 `mean_fp32_client_deltas` 聚合；`sum_delta` 每轮先 `zero_()`，否则未初始化的 `empty_like` 会把 NaN 带进全局权重。

## 运行

包内是同目录扁平导入，必须先 `cd` 进包目录。`bfic_500b4_run.sh` 已经处理了这些，正常用法是：

```bash
# 单组
bfic_500b4_run.sh <state_root> <python> <task> <arm> <seed>

# 单机串行
bfic_500b4_queue.sh <state_root> <python> sst2 sst5 mnli rte qnli
```

`<state_root>` 需含：

- `manifests/<TAG>/`：本包自身，脚本从 `$root/manifests/$tag` 找 `bfic_entry.py`
- `manifests/<SOURCE>/`：`SOURCE = opt_glue_pair_label50c200_20261205`，提供 `acl_table1_tasks.py`、`zo_native_shared.py`、`zo_cuda_directions.py`
- `opt_sst2_v1/`、`acl_table1/`、`opt_glue_dense_v1/`：五任务数据，哈希固定在 `bfic_config.py`

输出：`runs/<TAG>/<task>/seed-<n>/<arm>/` 下的 `rounds.sqlite`、`diagnostics.jsonl`、`state/`、`final.json`；日志在 `logs/<TAG>/`。

## 自检与预检

```bash
# A–H 自检（CPU 小模型，分钟量级）
python bfic_tests.py <state_root>

# 真实 OPT-1.3B 单轮预检（数分钟，含首次编译）
python bfic_multitask_preflight.py <state_root> <task>
```

`bfic_tests.py` 覆盖方向等价性、草图一致性、密码本覆盖、前向预算、聚合与重放校验等断言，末行输出 `{"total": N, "passed": N, "failed": 0}`，有失败时退出码为 1。

## 两处已知的陈旧内部引用

文件按产出结果时的原始字节发布，其中两处注释/常量停留在更早的 200 轮版本，不影响任何已报告的数字：

1. `bfic_report.py` 的文档字符串写作「24 formal BFIC-GLUE runs」，实际矩阵是 5 任务 × 3 臂 × 3 种子 = 45 组。
2. `bfic_tests.py` 把 `<root>/manifests/opt_glue_clients200_20261205` 插入 `sys.path`，仅用于导入 `acl_table1_tasks`。若复现时源快照目录名不同，改这一行的目录名即可，其余不用动。

## 依赖

Python 3.12、`torch`（实测 2.8 与 2.9 均可，跨机重放逐位通过）、`triton`、`numpy`、`networkx`、`transformers`、`pyarrow`。方向生成依赖 Triton 的 `tl.randn`，CPU 上只能跑 `bfic_tests.py` 的小模型路径，正式训练需要 NVIDIA GPU（单卡峰值约 20 GiB）。
