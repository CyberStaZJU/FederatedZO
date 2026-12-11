# BFIC 实现

BFIC（Blockwise Functional-Innovation Codebook）的训练包，用于 OPT-1.3B 上的同步联邦全参数零阶微调。包内包含正式入口、自检、预检和报告工具，SHA256SUMS 可校验包内文件。

方法描述、超参与复现步骤见 [docs/bfic.md](../docs/bfic.md)。

本目录保留 BFIC 训练包代码身份。当前项目记录中的正式比较使用 BFIC-Full 与 FedMeZO、FedKSeed、DeComFL，实验结果和历史运行包不提交到 GitHub。运行时所需的数据、源快照和状态目录位于训练节点。

## 模块

| 文件 | 作用 |
| --- | --- |
| bfic_config.py | 协议常量、五任务数据哈希、句对提示格式、BFIC 超参和 RNG 流标签 |
| bfic_rng.py | 计数器寻址稀疏方向和完整方向重建 |
| bfic_features.py | 块布局、激活缓存和功能响应特征 |
| bfic_state.py | 客户端密码本、Bayesian/Kalman 状态和 RLS 预测器 |
| bfic_model.py | BFIC 训练器、客户端状态和服务端聚合 |
| bfic_entry.py | 正式训练入口，写入 SQLite 和诊断记录 |
| bfic_report.py | 汇总运行结果 |
| bfic_multitask_preflight.py | 真实模型单轮预检 |
| bfic_tests.py | CPU 小模型自检 |
| bfic_500b4_run.sh | 单组运行包装 |
| bfic_500b4_queue.sh | 单机串行队列 |

## 运行

    cd bfic
    ./bfic_500b4_run.sh <state_root> <python> <task> <arm> <seed>
    ./bfic_500b4_queue.sh <state_root> <python> sst2 sst5 mnli rte qnli

<state_root> 需含外部源快照和五个任务的数据目录。正式运行的输出写入 runs/，日志写入 logs/，均位于状态目录。

## 自检与预检

    cd bfic
    python bfic_tests.py <state_root>
    python bfic_multitask_preflight.py <state_root> <task>

自检覆盖方向等价性、功能草图、密码本覆盖、前向预算、聚合和重放校验。正式训练需要 NVIDIA GPU，CPU 仅支持小模型自检路径。

## 依赖

Python 3.12、PyTorch、Triton、NumPy、NetworkX、Transformers 和 PyArrow。正式方向生成依赖 Triton 的 tl.randn。