# FedMeZO 与逐步换块的配对实验

当前主实验在 OpenLLaMA-3B v2 上训练 LoRA，秩 128，alpha 256。固定 FedMeZO 上游版本为 `lingzhq/FedMeZO@fff83fa7dcb2ab3be6f8f0f4af2976ca3bf3e8a4`，模型修订为 `bce5d60d3b0c68318862270ec4e794d83308d80a`。

| 数据集 | 学习率 | 留出样本 | 训练种子 |
|---|---:|---:|---|
| Fed-GSM8K | 2.5e-5 | 75 | 0、1、2 |
| Fed-CodeAlpaca | 2e-5 | 60 | 0、1、2 |

每组使用固定的种子 0 数据划分。三个客户端全部参与，每端 30 个本地步，每批一条样本，扰动幅度 0.001，每通信轮 180 次训练前向，共 500 轮。每个任务和训练种子的 FedMeZO、逐步换块共享起始模型与样本顺序。逐步换块在每个本地步给三个客户端分配互补的交错坐标，下一个本地步轮转一次。服务器将客户端净更新以 FP32 相加。DeComFL 与 FedKSeed 使用相同前向预算，各自保留共享方向单侧差分、有限种子池双侧差分的实现。

从仓库根目录生成一个新的运行代码目录，供训练节点的实验根目录使用。

```bash
bash launchers/kdd_build_repro.sh ./repro
```

实验根目录应含已准备的 `verified-model/`、`data/{gsm8k,code}-0.pt`、`logs/`，以及生成的 `repro/`。训练使用 CUDA PyTorch、Transformers 4.57.1、PEFT 0.17.1。CodeAlpaca 的训练种子 1 配对启动示例如下。每个方法在 `runs/code/seed-1/` 下分别保存评估历史和可恢复检查点。

```bash
CUDA_VISIBLE_DEVICES=0 python -Bu repro/code-pair-seeds/kdd_rr_code_pair.py "$PWD" code --seed 1 --through-round 500
```

GSM8K 的配对入口为 `repro/kdd_rr_gsm_pair.py`，CodeAlpaca 为 `repro/code-pair-seeds/kdd_rr_code_pair.py`。两任务的 DeComFL、FedKSeed 种子 1、2 均用 `repro/native-multiseed/kdd_native_multiseed.py`。数据准备、原始训练和绘图入口在 `launchers/`。绘图脚本读取 desktop 与 gpuserver 的种子 0 实测记录，展示逐步换块、FedMeZO、DeComFL、FedKSeed 和 GSM8K 已暂停的 ACL 对照。
