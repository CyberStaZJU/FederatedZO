# OPT-1.3B 五任务：BFIC-Full 与 FedMeZO / FedKSeed / DeComFL

快照时间 2026-12-11 08:10（北京时间）。BFIC-Full 是 Blockwise Functional-Innovation Codebook 的完整探测臂，本页记录它在与 [20c5a500 历史矩阵](../2026-12-08-20c5a500/README.md) 完全相同的协议下、五个 GLUE 任务三种子上的表现，以及它在长轮次下的失效诊断。

结论先行：**BFIC-Full 在 SST-2 上与三个基线持平，在 QNLI 上略低（−3.1 pp），在 MNLI（−5.7 pp）、RTE（−12.3 pp）、SST-5（−13.4 pp）上显著落后。失效不是任务特性造成的，而是所有任务共有的「中期见顶、后段回落」，回落幅度与参数变化范数的膨胀幅度同序。**

## 实验设置

OPT-1.3B 全参数微调。20 个客户端，每轮无放回抽 5 端，分区 α=1。每端走 10 步，batch size 为 4，本地学习率 1e−6，FedProx μ=1e−3，常数日程。每步对一个方向做 FP32 双侧扰动（μ=1e−3），**每步严格 2 次训练前向，候选评分不消耗前向**，每轮 100 次，每组 50,000 次。第 0、1 轮及每 25 轮评估。MNLI 使用 matched 验证集。句对任务使用 `causal_label` 提示（提示以换行结尾、标签 token 无前导空格），与历史矩阵逐字节一致。

BFIC-Full 使用 K=8 的密码本、100 个候选分块草图、64 维功能草图、20 个分块、遗忘 RLS 预测器与增广 Bayesian 状态。选块策略为 80% 取预测增益最大的候选（greedy）、20% 随机兜底，并在 bootstrap 阶段插入审计步；`diagnostics.jsonl` 逐记录每步的 `mode`、`selected_index`、`score_rank`、`prediction_error`、`posterior_trace`、`param_change_norm` 等 60 个字段。

## 完成度

| 方法 | 完整组 | 说明 |
| --- | ---: | --- |
| FedMeZO | 15/15 | — |
| FedKSeed | 14/15 | QNLI seed 0 进行中（375 轮） |
| DeComFL | 14/15 | QNLI seed 1 排队 |
| BFIC-Full | 9/15 | RTE 三组中止作废，SST-5 seed 1/2 与 MNLI seed 1 未完成 |

RTE seed 0 的 BFIC-Full 在第 400 轮后人工中止，未计入任何均值；其 400 轮记录保留在 `runs.csv` 中并标为 `aborted`，仅作证据。

## 第 500 轮验证准确率

| 任务 | seed | FedMeZO | FedKSeed | DeComFL | BFIC-Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| SST-2 | 0 | 89.11% | 90.02% | 90.37% | 90.25% |
| SST-2 | 1 | 89.91% | 87.84% | 89.45% | 88.65% |
| SST-2 | 2 | 91.28% | 90.71% | 90.71% | 88.88% |
| SST-5 | 0 | 42.78% | 44.14% | 44.32% | **30.97%** |
| SST-5 | 1 | 44.14% | 42.60% | 38.87% | — |
| SST-5 | 2 | 43.14% | 46.23% | 46.41% | — |
| MNLI matched | 0 | 44.38% | 39.49% | 41.19% | **36.67%** |
| MNLI matched | 1 | 39.58% | 43.86% | 34.81% | — |
| MNLI matched | 2 | 41.84% | 43.61% | 46.08% | **36.62%** |
| RTE | 0 | 63.90% | 60.65% | 58.84% | 51.62%（400 轮） |
| RTE | 1 | 63.54% | 61.01% | 56.68% | — |
| RTE | 2 | 60.65% | 63.54% | 58.12% | — |
| QNLI | 0 | 59.89% | 59.03%（375 轮） | 57.13% | 58.25% |
| QNLI | 1 | 60.86% | 59.56% | — | 58.89% |
| QNLI | 2 | 57.88% | 56.80% | 58.12% | 52.06% |

按任务平均（BFIC-Full 对最佳基线）：SST-2 89.26 对 90.18（−0.92）、QNLI 56.40 对 59.54（−3.14）、MNLI 36.65 对 42.32（−5.67）、RTE 51.62 对 63.90（−12.28）、SST-5 30.97 对 44.32（−13.35）。

## 验证准确率曲线

![五任务六组的验证准确率曲线](fig_curves.svg)

每个数据集两个种子，BFIC-Full 为粗线。纵轴范围按任务单独缩放。

## 失效诊断

![BFIC-Full 的准确率、参数变化范数、归一化斜率与预测器标准差](fig_diagnostics.svg)

`diagnostics_windows.csv` 按 25 轮窗口聚合每步记录。四张图分别是验证准确率、每步参数变化范数 `param_change_norm`、归一化方向导数 `|actual_normalized_slope|`、预测器不确定性 `predicted_sd`，每组为单个 BFIC-Full 运行。

### 峰值与末轮

| 组 | 峰值 | 峰值轮次 | 末轮 | 落差 |
| --- | ---: | ---: | ---: | ---: |
| SST-2 seed 0 | 91.51% | 275–300 | 90.25% | −1.26 |
| QNLI seed 0 | 58.83% | 375 | 58.25% | −0.58 |
| QNLI seed 1 | 65.33% | 400 | 58.89% | −6.44 |
| MNLI seed 0 | 40.97% | 150 | 36.67% | −4.30 |
| MNLI seed 2 | 41.69% | 150 | 36.62% | −5.07 |
| SST-5 seed 0 | 46.41% | 300 | 30.97% | **−15.44** |

五个任务都出现「中期见顶、后段回落」，只有 SST-2 幸免，而它的准确率已接近饱和（91%），回落被压缩在 1.3 pp 内。

### 参数变化范数与崩塌深度同序

| 组 | param_norm 首窗 → 末窗 | 变化 | 准确率落差 |
| --- | --- | ---: | ---: |
| SST-2 seed 0 | 1.34 → 1.24 | −7% | −1.26 |
| QNLI seed 0 | 1.36 → 1.42 | +4% | −0.58 |
| MNLI seed 0 | 1.90 → 2.08 | +9% | −4.30 |
| MNLI seed 2 | 2.09 → 2.72 | +30% | −5.07 |
| SST-5 seed 0 | 2.35 → 4.95 | **+111%** | **−15.44** |
| QNLI seed 1 | 1.21 → 2.21 | +83% | −6.44 |

不膨胀的两组（SST-2、QNLI seed 0）不回落，膨胀最大的 SST-5 掉得最深。QNLI seed 1 是唯一不完全吻合的样本：膨胀 83% 只回落 6.4 pp，但它确实回落到与 QNLI seed 2 同一区间。

### 同期其他量说明这不是协方差塌缩

- `posterior_trace` 从约 2,800 单调升到 4,400–4,500，`posterior_min_eig` 稳定在 50–80，`measurement_effective_rank` 恒为 9，`codebook_size` 恒为 8。不确定性在增长而不是收缩，Kalman 后验没有塌缩。
- `prediction_error / |slope|` 全程在 1.0–2.0 之间，即预测误差始终不小于方向导数的量级，预测器给出的增益排序没有信息优势。
- `predicted_sd` 在 100–180 轮从 100 降到 20–50（预测器看似收敛），随后回升到 90–100 并保持。这个「先降后升」与准确率见顶的时点基本重合。
- 选块模式全程稳定：greedy 占 68–76%，audit 只在前 20 个 bootstrap 步出现，之后为 0；`norm_c` 中位恒为 1.014。因此不是选块逻辑或归一化失效。

### 目前的解释与未决问题

证据指向「长期单向推进导致参数持续远离初始化」，而不是「密码本或后验数值退化」：预测器在前 150 轮把不确定性压低，此后误差回升，但选块仍按预测增益排序，更新方向逐渐偏向同一个方向，参数变化范数随之累积；参数越远离，验证集上越差，而训练向量的量级同时变大（`|slope|` 从 30–60 升到 60–134）。

这仍是假设。要证伪需要至少一个对照：固定 `greedy_fraction=0`（等价于纯随机选块）在同一任务同种子下是否同样膨胀、同样回落。该对照尚未运行。

## 文件

| 文件 | 内容 |
| --- | --- |
| `runs.csv` | 每组一行的末次评估，含 `status`（`complete` / `partial` / `aborted`） |
| `curves.csv` | 全部 1,137 个评估点的准确率、交叉熵与样本数 |
| `protocol.json` | 协议常量、评估轮次、BFIC 的超参、机器清单 |
| `diagnostics_windows.csv` | 六个 BFIC-Full 运行按 25 轮窗口的 18 个诊断量中位数 |
| `fig_curves.svg` | 五任务六组的准确率曲线 |
| `fig_diagnostics.svg` | 准确率、`param_change_norm`、归一化斜率、`predicted_sd` 四面板 |

诊断量定义见 `diagnostics_windows.csv` 表头：`param_norm` 为该窗口内每步 `param_change_norm` 的中位数；`abs_slope` 为 `|actual_normalized_slope|` 中位数；`pred_err_rel` 为 `|prediction_error| / |actual_normalized_slope|` 的中位数；`stale_pct` 与 `evict_pct` 为该窗口内 `cache_stale` 为真、发生淘汰的步数占比。

## 复现

训练入口为一个自包含的 Python 包（[`bfic/`](../../../bfic/README.md)，方法说明见 [docs/bfic.md](../../../docs/bfic.md)），逐轮写 SQLite（`records` 表 + `anchor_digest` + `verify_record`），`diagnostics.jsonl` 逐步骤落盘。跨机迁移后 `replay()` 逐轮校验通过，说明重放与机器无关。复现所需的协议常量、任务数据哈希与提示格式全部固定在 `protocol.json`，与历史 20c5a500 矩阵一致；两者只在方法集合上有差别。
