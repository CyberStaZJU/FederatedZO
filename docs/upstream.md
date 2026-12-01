# 代码来源

- **FedKSeed 与 FedKSeed-Pro。** Qin 等人发布的两个 GitHub 入口均包含这两个方法。维护分支的客户端在 `MeZOOptimizer` 和 `MeZOBiasOptimizer` 间切换，标准版优化器每步用一次正扰动和一次负扰动的损失。这里的实验使用相同的种子池机制，并接到 ACL 分类任务。 [ICML 论文](https://proceedings.mlr.press/v235/qin24a.html) · [固定源码](https://github.com/alibaba/FederatedScope/tree/6a9027bda5a72d061514b745cb44472a2804e31d) · [客户端](https://github.com/alibaba/FederatedScope/blob/6a9027bda5a72d061514b745cb44472a2804e31d/client.py)
- **FedZO。** Fang 等人的原始公开实现包含黑盒图像攻击实验。FedKSeed 论文将 FedZO 用作大模型对照，但在该论文的两个作者代码入口中未找到这套大模型适配的训练入口和配置。 [原始 FedZO](https://github.com/wenzhifang/FedZO/tree/b337c81112cb8dde86ddb088ef042d2a9b37834a) · [FedKSeed 论文实验节](https://proceedings.mlr.press/v235/qin24a.html)
- **FedMeZO。** FedKSeed 将其定义为客户端用 MeZO 做本地更新，服务器做 FedAvg。核读 FedKSeed 的公开发布包未找到这一对照的训练入口和配置。MeZO 作者代码可以用于实现这一定义。KDD 2024 另有同名方法及代码。 [FedKSeed 论文第 5 页](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24a/qin24a.pdf#page=5) · [MeZO](https://github.com/princeton-nlp/MeZO) · [KDD FedMeZO](https://github.com/lingzhq/FedMeZO)
- **DeComFL。** 训练身份校验使用固定的上游提交。本仓库的实验入口在 ACL 的模型、数据和预算下执行 DeComFL。 [上游固定提交](https://github.com/ZidongLiu/DeComFL/tree/7fbab7725ae54c71f64019598da5b9c5d77656d8)
- **ACL Ours。** 本地方向、斜率重建和动量更新按论文公式实现。当前正式对照使用式 (6) 的字面重建与本项目明确记录的退火配置。 [ACL 论文](https://aclanthology.org/2026.acl-long.1851/)
