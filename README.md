# FederatedZO

[最新 OPT-1.3B 五任务三种子进度](results/opt-glue/2026-12-08-20c5a500/README.md) · 20 端每轮抽 5 端，FedMeZO、FedKSeed、DeComFL，每组目标 500 轮。

[BFIC-Full 在相同协议下的五任务结果与失效诊断](results/opt-glue/2026-12-10-bfic-500b4/README.md) · 与上条同协议（batch 4、500 轮、lr 1e−6），记录该臂在 MNLI / RTE / SST-5 上的后段回落及其与参数变化范数的对应关系。实现见 [bfic/](bfic/README.md) · [方法与复现](docs/bfic.md)。

Fed-GSM8K 与 Fed-CodeAlpaca 的 OpenLLaMA-3B v2 实验比较 FedMeZO、逐步换块、DeComFL 和 FedKSeed。每组 500 轮，使用三个配对种子。[训练设置与复现入口](docs/kdd_pair.md) · [KDD 四任务后段余弦结果](results/kdd/2026-12-04-server-tail-cosine/README.md) · [KDD 三任务结果快照](results/kdd/2026-12-04/README.md)

在 OPT‑1.3B 和 LLaMA‑3.2‑3B 上做同步联邦全参数零阶微调。当前实验覆盖 SST‑2、SST‑5、MNLI、RTE、QNLI，主随机种子为 `20261130`，另外两个为 `20261201` 和 `20261202`。

## 正式实验设置

矩阵共登记 180 组，每组目标为 100 轮。先派发单侧 A、FedMeZO、FedKSeed 共 90 组，再依次派发 DeComFL 与 ACL Ours 各 30 组。FedZO 的 30 组暂缓。[任务分配](configs/zo_native_matrix100.json) · [100 轮部署及续训](docs/zo_native_matrix100.md)

| 方法 | 学习率 | 每客户端本地步的方向数 | 每步训练前向 | 100 轮 OPT / LLaMA 训练前向 |
| --- | ---: | ---: | ---: | ---: |
| 单侧 A | 1e−6 | 1 | 2 | 20,000 / 10,000 |
| FedKSeed | 1e−6 | 1 | 2 | 20,000 / 10,000 |
| DeComFL | 1e−6 | 1 | 2 | 20,000 / 10,000 |
| ACL Ours | 1e−4 | 1 | 2 | 20,000 / 10,000 |
| FedZO | 1e−6 | 50 | 51 | 510,000 / 255,000 |
| FedMeZO | 1e−6 | 1 | 2 | 20,000 / 10,000 |

OPT 使用 20 个客户端，LLaMA 使用 10 个，全部参与。每轮各客户端执行 5 步，每批 4 条，最大长度 128，Dirichlet α=0.5，扰动幅度 μ=1e−3。每 5 轮记录验证集准确率和交叉熵，MNLI 使用 matched 验证集。表中的前向次数按批次调用计，训练重算和评估另计。

A 使用 FP32、交错分块、逐轮轮转与分块求和。每步用同一批数据计算未扰动损失和正扰动损失。FedKSeed 使用 4,096 个候选种子与正负两点差分。DeComFL 与 ACL Ours 的当前变体每步计算一次未扰动损失和一次正扰动损失。单侧 A 的 CUDA 聚合复用客户端的权重空间，按保存的种子和标量逐块更新，再把服务器权重复制回 CPU。FedKSeed-Pro 的偏采样配置与显存测试入口也已收录。

ACL Ours 的服务器重建使用 `eq6_literal`，ε=1e−8。第 1–5 轮 β=(0,0)，第 6–40 轮以余弦升到 (0.9,0.99)，第 41–100 轮固定。β 日程是本项目补全。 [ACL 论文](https://aclanthology.org/2026.acl-long.1851/)

- [基础训练配置](configs/zo_native_fp32.json) · [单方向 A 配置](configs/zo_native_A_q1_fp32.json) · [FedKSeed-Pro 配置](configs/zo_native_fedkseed_pro_fp32.json)
- [三种子任务分配](configs/zo_native_baselines_3seeds.json) · [ACL LLaMA 队列](configs/zo_native_acl_llama_dual.json) · [ACL OPT 队列](configs/zo_native_acl_opt_parallel.json)
- [70 轮动量表](configs/zo_native_acl_annealed_0p9_0p99_betas_70.json) · [已有检查点的续训清单](configs/zo_native_extend70.json)

## FedZO 和 KDD FedMeZO

按作者代码复现球面单侧 FedZO 和固定学习率的双侧 FedMeZO。复用上述两个模型、五项任务、三个种子及客户端设置。两种方法均登记了 100 轮配置，每 5 轮评估。当前派发 FedMeZO。FedZO 每步 51 次训练前向，FedMeZO 每步 2 次。

[复现说明与出处](docs/fedzo_fedmezo.md) · [实验配置](configs/zo_native_fedzo_fedmezo.json) · [部署固定包](deployments/zo_native_fedzo_fedmezo_20261202)

## 新任务

在 Linux CUDA 主机上建立独立环境。desktop 的 Python 3.12、PyTorch 2.9.1 (CUDA 12.8) 依赖定义与锁文件在 [configs/desktop_project](configs/desktop_project)。使用获准访问的基础版权重，准备一处项目状态目录和一张已分配的 GPU。

```bash
uv sync --locked --project configs/desktop_project
PY="$PWD/configs/desktop_project/.venv/bin/python"
STATE=/path/to/experiment-state
mkdir -p "$STATE/acl_table1" "$STATE/repos"
git clone https://github.com/ZidongLiu/DeComFL.git "$STATE/repos/DeComFL"
git -C "$STATE/repos/DeComFL" checkout --detach 7fbab7725ae54c71f64019598da5b9c5d77656d8

"$PY" launchers/acl_table1_autodl_assets.py "$STATE/acl_table1" opt configs/zo_native_fp32.json
(cd "$STATE" && sha256sum -c "$OLDPWD/configs/acl_table1_inputs.sha256" \
              && sha256sum -c "$OLDPWD/configs/acl_table1_opt_assets.sha256")
```

LLaMA 权重使用 `meta-llama/Llama-3.2-3B` 修订 `13afe5124825b4f3751f836b40dafda64c1ed062`。可对照 [LLaMA 文件清单](deployments/zo_native_baselines_3seeds_balanced_20261201/llama-verified.json) 验证本地资产，然后在命令行指定 `--model-folder`。

下列示例启动主种子的 OPT SST‑2 单侧 A。在续训已有检查点时，先读下一节。

```bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

"$PY" launchers/zo_native.py "$STATE/acl_table1" "$STATE/runs/new" opt sst2 A \
  --config configs/zo_native_A_q1_fp32.json --lr 1e-6 --rounds 100
```

正式训练由 [100 轮入口](deployments/zo_native_matrix100_20261202/zo_native_matrix100.py) 解析每组配置、种子和输出目录，ACL Ours 的动量日程也由该入口生成。

## 部署和检查点续训

`launchers/` 和 `configs/` 保存本机当前源码、实验设置和调度脚本。`deployments/` 保存已部署的固定包。每包的 `SHA256SUMS` 可从包内核验。配置中的实例编号和分配路径对应本次实验。

同一轮的客户端上传记录以 SQLite 检查点逐个提交。续训核对检查点记录的源码哈希、配置、软件版本和 GPU，再用已完成轮次的标量与种子重建模型。用 [续训入口](deployments/zo_native_extend70_20261202/zo_native_extend70.py) 将白名单内的前缀复制到独立的 70 轮目录。21 组从第 50 轮接力，ACL Ours 的 OPT SST‑2 主种子从选定的第 10 轮接力。

| 固定包 | 用途 |
| --- | --- |
| [FP32](deployments/zo_native_fp32_20261201)、[50 轮启动](deployments/zo_native_formal_20261201) | FedKSeed、DeComFL 的原始正式运行与续训 |
| [单方向 A](deployments/zo_native_A_q1_20261201) | A 的 50 轮检查点及原始代码 |
| [三种子](deployments/zo_native_baselines_3seeds_balanced_20261201) | 原 Slurm 分配及解析后的种子配置 |
| [ACL 短测](deployments/zo_native_acl_eq6_1e4_5e4_20261202) | OPT SST‑2 学习率短测与第 10 轮续训源代码 |
| [ACL LLaMA](deployments/zo_native_acl_llama_parallel_20261202)、[ACL OPT](deployments/zo_native_acl_opt_parallel_20261202) | 当前 AutoDL 队列，包含单卡并发的显存和主机内存检查 |
| [70 轮续训](deployments/zo_native_extend70_20261202) | 原检查点识别、验证与续训 |
| [100 轮正式矩阵](deployments/zo_native_matrix100_20261202) | 180 组分配、旧检查点续训与 Slurm 接力 |

```bash
"$PY" launchers/zo_native_verify.py --device cpu
"$PY" launchers/zo_native_curve.py /path/to/progress.sqlite --require-final
```

模型、数据、运行状态和检查点存放在训练节点。公开上游及适配出处见 [代码来源](docs/upstream.md)。
