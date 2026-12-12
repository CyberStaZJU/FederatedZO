# THAP v2 到 BFIC-DecayTrust 的逐项实现变更

| 位置 | fix1 行为 | THAP v2 行为 | 验证入口 |
|---|---|---|---|
| `bfic_model.py` `local_step` | THAP v2 使用固定 `0.80 * innovation_skill * cache_confidence` | 新增单调 `p_cap(round)`，并乘独立的 `innovation_skill`、`signal_confidence` 和缓存可信度 | `bfic_tests.py` 的 S6a-S6c |
| `bfic_model.py` 候选选择 | 预测器准备好后可恢复较高贪心概率 | 轮次上限只递减，不会被预测器恢复到高比例；证据不足时均匀随机 | `greedy_probability_cap`、诊断 JSONL |
| `bfic_state.py` 信号状态 | 没有单独的方向测量信噪门控 | 用随机探索样本的 batch-4 增量信号与 `R_effective` 维护滚动 `signal_confidence` | `observe_signal_confidence`、状态快照 |
| `bfic_model.py` RLS | 用完整混合斜率训练混合方向 predictor | 只用预观测历史基线残差估计的新方向目标，按观测噪声加权，缺失特征时跳过 | `residual_target`、`residual_prediction_error` 日志字段 |
| `bfic_model.py` 观测噪声 | 只有固定观测噪声 | 从同一批次两侧损失得到配对逐样本 `R_sample`，与固定项合成 `R_effective` | `R_sample`、`R_effective` 字段 |
| `bfic_model.py` 特征时序 | 选择和准入没有清晰区分缓存时点 | 选择只读 premeasurement cache，准入只读两次前向后的 postmeasurement feature | `feature_phase`、`cache_valid_before_measurement` |
| `bfic_state.py` 审计 | 固定审计和异常条件共用旧状态逻辑 | 固定 10 步审计保证辨识，额外 5 步网格由 `identification_need` 触发主动动作 | `should_audit`、`audit_criterion` |
| `bfic_state.py` 审计动作 | 历史组合单一 | 从可信历史、最大不确定坐标、平衡符号和受控微扰动作中按信息增益和即时项选择 | `audit_coefficients`、`audit_info_gain` |
| `bfic_state.py` 码字准入 | 创新度足够就可能进入字典 | 需有效 post 特征、有效残差证据、novelty、20 步冷却，固定容量条目最短驻留 80 步 | S8-S11、K5-K6 |
| `bfic_state.py` 使用统计 | `touch_history` 每步刷新所有码字 | 只对本步非零系数方向增加 `use_count` 和 `last_used_step` | S10 |
| `bfic_state.py` posterior | 码字方差和 `P` 可能失配 | 每次漂移、审计、重排都由 `diag(P)` 同步码字方差，种子映射后计算秩 | K1-K4 |
| `bfic_features.py` | 特征尺度可随候选池独立变化 | 每客户端第一次有效缓存建立固定尺度，历史和新候选共享单位 | README、P3 |
| `bfic_main_entry.py` / `bfic_entry.py` | THAP 运行臂固定为 `bfic_thap_full` | 隔离为 `bfic_decaytrust`，使用独立 tag 和输出目录 | parser choices、运行 manifest |
