# FedZO 与 KDD FedMeZO 复现

## 与原作的对应关系

- **FedZO，静态核读。** 从球面均匀采样方向，重复使用同一批的参考损失，按 `d / (μq)` 乘方向加权和。每个客户端顺序执行本地 SGD，服务器等权平均客户端模型差。采用作者代码中的无信道噪声分支。 [方向与估计器](https://github.com/wenzhifang/FedZO/blob/b337c81112cb8dde86ddb088ef042d2a9b37834a/blackbox_attack/src/ObjFunc.py#L27-L41) · [差分系数](https://github.com/wenzhifang/FedZO/blob/b337c81112cb8dde86ddb088ef042d2a9b37834a/blackbox_attack/src/ObjFunc.py#L85-L100) · [服务器](https://github.com/wenzhifang/FedZO/blob/b337c81112cb8dde86ddb088ef042d2a9b37834a/blackbox_attack/src/alg_FedZO.py#L212-L255)
- **FedMeZO，静态核读。** 保留 KDD 公开实现中每个本地步抽一个新高斯方向、一次正扰动与一次负扰动的中心差分、同种子原位重放和 FedAvg。采用代码中的 `frozen` 学习率模式及零权重衰减。`frozen` 在此指固定学习率，全模型参数参与优化。服务器原代码按本轮实际训练的样本数加权。本协议中每个客户端都处理 `5 × 4` 条，权重因此相同。 [本地训练器](https://github.com/lingzhq/FedMeZO/blob/fff83fa7dcb2ab3be6f8f0f4af2976ca3bf3e8a4/federatedscope/llm/trainer/mezo_trainer.py#L38-L105) · [固定学习率分支](https://github.com/lingzhq/FedMeZO/blob/fff83fa7dcb2ab3be6f8f0f4af2976ca3bf3e8a4/federatedscope/core/trainers/trainer.py#L290-L320) · [服务器](https://github.com/lingzhq/FedMeZO/blob/fff83fa7dcb2ab3be6f8f0f4af2976ca3bf3e8a4/federatedscope/core/aggregators/clients_avg_aggregator.py#L58-L94)

本项目保持原有任务、基础版权重、FP32、Dirichlet α=0.5、OPT 20 端、LLaMA 10 端、全参与、5 本地步、批次 4、μ=1e−3。种子为 20261130、20261201、20261202，按相同验证集每 5 轮评估。FedZO 取 50 个方向，比照 DeComFL 的每步查询预算。两个方法的学习率采用现有通用对照的 1e−6。70 轮连续运行，在 50 和 70 轮都保留评估记录。 [配置](../configs/zo_native_fedzo_fedmezo.json) · [基础设置](../configs/zo_native_fp32.json)

| 方法 | 本地步训练前向 | 50 轮 OPT / LLaMA | 70 轮 OPT / LLaMA |
| --- | ---: | ---: | ---: |
| FedZO | 51 | 255,000 / 127,500 | 357,000 / 178,500 |
| FedMeZO | 2 | 10,000 / 5,000 | 14,000 / 7,000 |

训练前向预算按客户端数 × 5 本地步 × 每步查询 × 轮次计算。评估和中断重算另计。

## 仿真与恢复

服务器以 Philox 重建本地模型差，再聚合。实数下等价于平均客户端最终权重，FP32 中有原位还原和加法顺序带来的舍入差异。FedZO 将每个方向的逆范数与种子、斜率一同写入 SQLite，每 5 轮原子保存一份滚动 FP32 服务器权重。FedMeZO 由 SQLite 的种子和斜率恢复。真实联邦中两个作者协议通信的是模型或模型差，复现仿真的检查点格式只用于重放与续训。 [训练入口](../launchers/zo_native.py)

已在 desktop 和 gpuserver 对最终训练代码运行 CPU 小模型检查，FedZO 与 FedMeZO 均通过密集公式、前向计数与中断恢复对照。三客户端、两本地步、三轮的断言查询数分别为 918 和 36，FedZO 从第 1 轮滚动快照重新加载后逐元素等于未中断运行。命令为 `python zo_native_verify.py --device cpu`，两台节点的日志均在 `logs/zo_native_fedzo_fedmezo_20261202/cpu-verify.log`。 [验证代码](../launchers/zo_native_verify.py)

desktop 和 gpuserver 使用 `manifests/zo_native_fedzo_fedmezo_20261202/`。AutoDL 使用 `manifests/zo_native_fedzo_fedmezo_autodl_20261202/`，运行时开启 `--scalar-checkpoint`。它保留每个客户端的 SQLite 记录、FedZO 逆范数和每次评估，使用确定性重放恢复服务器权重，节约 AutoDL 数据盘的 12 GiB 级稠密快照空间。两个固定包均带独立的 `SHA256SUMS`，使用相同算法和超参数。输出位于 `runs/<固定包名>/seed-<seed>/`。

gpuserver 的五个 Slurm 入口（5930–5934）覆盖 OPT 的 28 组。每段使用单卡、9,216 MiB 主机内存，三小时到限前提交接力作业。desktop 保留 OPT SST‑2 主种子的两组和两对 LLaMA 主种子对照，共 6 组。AutoDL 五个实例接其余 26 组 LLaMA。分配按模型、任务、方法和种子唯一核对。启新 LLaMA 时，空闲显存需达到 16 GiB，AutoDL 的空闲主机内存（含 cgroup 约束）需达到 36 GiB，desktop 为 28 GiB。 [分配清单](../configs/zo_native_fedzo_fedmezo_dispatch.json) · [实际调度入口](../launchers/zo_native_fedzo_fedmezo_dispatch.py) · [Slurm 入口](../launchers/zo_native_fedzo_fedmezo_queue.sh)
