# KDD 联邦零阶实验快照

采集时间（北京时间）为 2026-12-04 15:19。留出损失越低越好。

模型为 OpenLLaMA-3B v2，LoRA 秩 128。三端每轮 180 次训练前向，五端每轮 300 次，均另外执行留出评估。下图三端采用同一训练种子 0。

![三任务留出损失](curves.png)

| 数据集 | FedMeZO | Fisher 0–20 + 启动校正 EMA | Fisher 0–20 无动量 |
| --- | ---: | ---: | ---: |
| Dolly | 1.6081（500 轮） | 1.6162（500 轮） | 1.6366（500 轮） |
| GSM8K | 0.8078（500 轮） | 1.0651（210 轮） | 0.8863（500 轮） |
| CodeAlpaca | 1.0924（500 轮） | 1.2359（80 轮） | 1.0620（500 轮） |

Dolly 三组已在同预算验收，第 500 轮 EMA 为 1.6162，无动量为 1.6366，FedMeZO 为 1.6081。GSM8K 和 CodeAlpaca 的 EMA 曲线截至本次采集的最近评估轮。

DeComFL／FedKSeed 已有 13/18 组保存第 500 轮指标，续训组的当前检查点列在 [运行表](native-runs.csv)。

[逐轮曲线数据](curves.csv) · [FedMeZO 18 组末轮指标](fedmezo-500.csv) · [DeComFL 与 FedKSeed 运行表](native-runs.csv)
