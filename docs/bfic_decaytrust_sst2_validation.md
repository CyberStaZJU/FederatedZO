# BFIC-DecayTrust SST-2 验证记录

## 代码身份

- 本地补丁目录 `.workbuddy/repro/patches/bfic_glue_500b4_decaytrust_sst2_20261212/`
- 远端 manifest `/home/jczn2/ZeroOrderAsync_state/manifests/bfic_glue_500b4_decaytrust_sst2_main_20261212/`
- 运行 tag `bfic_glue_500b4_decaytrust_sst2_main_20261212`
- 运行臂 `bfic_decaytrust`
- 上游 DeComFL commit `7fbab7725ae54c71f64019598da5b9c5d77656d8`

## 实现范围

复用 THAP v2 的历史后验、主动审计、共享尺度、残差预测器、生命周期和两次前向协议。创新候选决策新增

`p_cap(r) = 0.05 + (0.70 - 0.05) * exp(-max(0, r - 10) / 130)`

实际贪心概率为 `p_cap * innovation_skill * signal_confidence * cache_confidence`。`innovation_skill` 只从随机创新探测的增量预测优势更新，`signal_confidence` 只从随机探测的观测信号与 `R_effective` 更新。历史利用继续由历史审计可信度控制。

## 已验证

- Python 编译检查通过。
- 配置 JSON 解析通过。
- desktop 上 32 项状态机、特征和协议测试通过。
- SST-2 真实预检通过，OPT-1.3B、FP32、20 客户端、5 个参与客户端、batch 4、单轮 100 次训练前向。
- 预检 GPU 为 RTX 5090 D，PyTorch `2.9.1+cu128`，CUDA `12.8`，单轮约 34.5 秒，峰值显存约 19.976 GiB。
- 正式 seed 0 于 2026-12-12 18:16（北京时间）启动。核验到第 23 轮时进程仍在运行，尚无正式最终结果。

## 解释边界

在正式 500 轮完成前，不汇报 BFIC-DecayTrust 的终值、峰值或与 THAP v2 的最终比较。已有 THAP v2 和外部 baseline 结果保持原目录，不能与本次新运行混写。
