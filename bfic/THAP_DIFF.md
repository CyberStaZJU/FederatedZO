# fix1 到 THAP v2 的逐项实现变更

| 位置 | fix1 行为 | THAP v2 行为 | 验证入口 |
|---|---|---|---|
| `bfic_model.py` `local_step` | 一个 predictor gate 同时影响历史和新候选 | `history_trust`、`innovation_skill`、`identification_need` 独立决策 | `bfic_tests.py` 的 S3-S6、M1-M5 |
| `bfic_model.py` 候选选择 | 预测混合导数后直接排序 | 只有随机创新样本证明增量预测有稳定正收益后，才按最终归一化组合的 descent LCB 贪心，否则均匀随机 | S4-S6、README 公式 |
| `bfic_model.py` RLS | 用完整混合斜率训练混合方向 predictor | 只用预观测历史基线残差估计的新方向目标，按观测噪声加权，缺失特征时跳过 | `residual_target`、`residual_prediction_error` 日志字段 |
| `bfic_model.py` 观测噪声 | 只有固定观测噪声 | 从同一批次两侧损失得到配对逐样本 `R_sample`，与固定项合成 `R_effective` | `R_sample`、`R_effective` 字段 |
| `bfic_model.py` 特征时序 | 选择和准入没有清晰区分缓存时点 | 选择只读 premeasurement cache，准入只读两次前向后的 postmeasurement feature | `feature_phase`、`cache_valid_before_measurement` |
| `bfic_state.py` 审计 | 固定审计和异常条件共用旧状态逻辑 | 固定 10 步审计保证辨识，额外 5 步网格由 `identification_need` 触发主动动作 | `should_audit`、`audit_criterion` |
| `bfic_state.py` 审计动作 | 历史组合单一 | 从可信历史、最大不确定坐标、平衡符号和受控微扰动作中按信息增益和即时项选择 | `audit_coefficients`、`audit_info_gain` |
| `bfic_state.py` 码字准入 | 创新度足够就可能进入字典 | 需有效 post 特征、有效残差证据、novelty、20 步冷却，固定容量条目最短驻留 80 步 | S8-S11、K5-K6 |
| `bfic_state.py` 使用统计 | `touch_history` 每步刷新所有码字 | 只对本步非零系数方向增加 `use_count` 和 `last_used_step` | S10 |
| `bfic_state.py` posterior | 码字方差和 `P` 可能失配 | 每次漂移、审计、重排都由 `diag(P)` 同步码字方差，种子映射后计算秩 | K1-K4 |
| `bfic_features.py` | 特征尺度可随候选池独立变化 | 每客户端第一次有效缓存建立固定尺度，历史和新候选共享单位 | README、P3 |
| `bfic_main_entry.py` / `baseline_entry.py` | BFIC 与 baseline 分散调度 | 单一 dispatcher，THAP 走 BFIC 入口，FedMeZO/FedKSeed/DeComFL 共用 baseline 入口 | 4 臂入口 choices 与协议校验 |
| `bfic_entry.py` | 入口同时接受 baseline 和历史随机臂 | 只接受 `bfic_thap_full`，避免正式矩阵产生第二套 BFIC 路径 | parser choices、运行 manifest |
