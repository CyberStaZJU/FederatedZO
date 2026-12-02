# 联邦零阶微调 100 轮矩阵

[180 组任务清单](../configs/zo_native_matrix100.json) · [训练与续训入口](../launchers/zo_native_matrix100.py) · [调度入口](../launchers/zo_native_matrix100_dispatch.py) · [Slurm 分段入口](../launchers/zo_native_matrix100_slurm.sh)

两个模型为 OPT‑1.3B 与 LLaMA‑3.2‑3B，数据集为 SST‑2、SST‑5、MNLI matched、RTE、QNLI，种子为 `20261130`、`20261201`、`20261202`。每组在第 0 轮及之后每 5 轮评估一次，结束时核对 100 轮的全部客户端上传与末轮评估。每组占用清单中的一个节点。

当前矩阵启用 150 组。第一阶段派发单侧 A、FedMeZO 和 FedKSeed 的 90 组，三个种子均可接力，同一张卡的候选任务优先派发种子 20261130。第二阶段派发 DeComFL 30 组，第三阶段派发 ACL Ours 30 组。FedZO 的 30 组暂缓。

| 方法 | 学习率 | 每个本地步的方向数 | 100 轮训练前向 OPT / LLaMA |
| --- | ---: | ---: | ---: |
| FedMeZO | 1e−6 | 1 | 20,000 / 10,000 |
| FedZO | 1e−6 | 50 | 510,000 / 255,000 |
| FedKSeed | 1e−6 | 1 | 20,000 / 10,000 |
| DeComFL | 1e−6 | 1 | 20,000 / 10,000 |
| ACL Ours | 1e−4 | 1 | 20,000 / 10,000 |
| 单侧 A | 1e−6 | 1 | 20,000 / 10,000 |

OPT 和 LLaMA 每轮分别有 20 和 10 端全员参与，每端 5 个本地步，每批 4 条样本。表内按训练前向批调用数计，评估单列。ACL 的 `eq6_literal` 日程在第 40 轮达到 β=(0.9, 0.99)，之后固定至第 100 轮。

DeComFL 和 ACL Ours 的单方向变体每步各测一次参考损失和正扰动损失，复用原有服务器更新。两种方法从基础权重开始，写到 `runs/zo_native_matrix100_20261202_single_direction/`。2026-12-02 在 gpuserver 的 CPU 和 desktop 5090 D 上执行 [核验入口](../launchers/zo_native_verify.py) 的两种单方向协议。三轮 × 三端 × 两步的各组实测 36 次训练前向，逐轮权重与直接实现一致，中断续跑与连续训练逐位一致。全模型在 100 轮正式队列中等待派发。


## GPU 聚合与检查点

CUDA 单侧 A 在服务器聚合时复用现有的客户端权重空间。服务器起点复制到 GPU 后，由原有 CUDA 内核按种子和块坐标重建方向，逐块更新，最后复制回 CPU。整模型比较使用实际第 1 轮上传包。OPT‑1.3B 和 LLaMA‑3.2‑3B 的聚合结果逐位一致。在 AutoDL 的一张 4090 D 上，OPT QNLI 的聚合由 45.93 秒降至 2.59 秒，LLaMA RTE 由 71.81 秒降至 4.87 秒。

[100 轮部署包](../deployments/zo_native_matrix100_20261202)保存原始源码和与检查点对应的三个优化版本。desktop 和 gpuserver 的训练入口根据完整源码哈希选择优化版本。已有检查点先备份，再用当前机器上的模型权重和真实上传包执行整模型比对，通过后保留原身份并登记新身份。续训先回放数据库里已有的客户端记录，然后从首个未完成的客户端继续训练。新任务按相同配置直接使用优化版本。[加速补丁](../patches/zo_a_workspace_aggregate.patch) · [整模型比较](../launchers/zo_a_aggregate_check.py)

## ACL Ours 学习率短测

OPT‑1.3B × SST‑2，种子 `20261130`，两档各跑 30 轮，使用正式动量表的前 30 轮。各档每步一个方向、两次前向，总计 6,000 次训练前向。每 5 轮保存开发集记录，第 20、25 和 30 轮的平均验证损失用于比较。[desktop 短测入口](../launchers/zo_acl_lr30_desktop.py)
