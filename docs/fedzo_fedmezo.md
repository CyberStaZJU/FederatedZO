# FedZO 与 FedMeZO 复现说明

本文档保留作者实现核读和共享训练入口说明。当前主线使用 BFIC-Full 作为主算法，FedMeZO、FedKSeed、DeComFL 作为同预算对照。

## 与原作的对应关系

- **FedZO，静态核读。** 从球面均匀采样方向，重复使用同一批的参考损失，按 d / (μq) 乘方向加权和。作者代码和固定提交见 [FedZO](https://github.com/wenzhifang/FedZO/tree/b337c81112cb8dde86ddb088ef042d2a9b37834a)。
- **FedMeZO，静态核读。** 每个本地步抽取一个新高斯方向，执行正负两点中心差分、同种子原位重放和 FedAvg。KDD 公开实现见 [FedMeZO](https://github.com/lingzhq/FedMeZO)，本仓库的共享入口是 [zo_native_fedzo_fedmezo.py](../launchers/zo_native_fedzo_fedmezo.py)。
- **FedKSeed。** 共享训练入口使用固定种子池机制，方法来源和固定源码见 [docs/upstream.md](upstream.md)。
- **DeComFL。** 运行时从外部状态目录加载固定上游 checkout，提交为 7fbab7725ae54c71f64019598da5b9c5d77656d8。

## 共享训练设置

当前项目的正式 BFIC 对照协议使用 OPT-1.3B、五个数据集、20 个客户端每轮抽 5 个、500 轮、batch size 4、每客户端每轮 10 个本地步、每步 2 次训练前向、lr=1e-6、mu=1e-3 和 seed 0/1/2。协议配置见 [zo_native_fp32.json](../configs/zo_native_fp32.json) 和 [zo_native_fedkseed_pro_fp32.json](../configs/zo_native_fedkseed_pro_fp32.json)。

训练入口只写入外部状态目录。模型、数据、日志、SQLite 断点和结果不进入本仓库。