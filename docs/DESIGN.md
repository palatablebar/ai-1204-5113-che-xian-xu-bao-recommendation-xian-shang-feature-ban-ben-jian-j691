# 系统设计文档 · 车险续保推荐线上特征版本兼容与缺失降级兜底（`insure_rec_features`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：以 SQLite WAL 核保契约版本表为核心，串联实时 v1/v2 报文解析、防穿越历史折分箱与 Welford 标准化、PSI 漂移监测与温度校准 OOD 拒识、四级静态群体基线兜底、配置摘要失效缓存及血缘审计台账，输出确定性可追溯的模型特征帧。
- 使用者与场景：搜推特征工程与风控策略工程师在车险续保核保契约升级、上游超时缺失及线上流量漂移场景下，验证跨版本特征等价性、缓存失效传播与降级兜底稳定性。
- **业务对象与输出**：对象：车险续保推荐实时特征报文与核保特征契约版本表；结果：完成跨版本分箱对齐与超时降级兜底的模型特征帧
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 实时续保报文解析 | 展平 v1/v2 报文、识别空值哨兵与超时字段、验拼批不变性与空正样本排序指标 | `POST /api/wire/parse` | `src/insure_rec_features/policy_wire_parser/wire_decoder.py` `src/insure_rec_features/policy_wire_parser/contracts.py` `src/insure_rec_features/policy_wire_parser/service.py` | `tests/test_policy_wire_parser.py` |
| 核保特征契约版本表 | 管理半开生效区间、执行 SQLite WAL 乐观锁升版并签发配置摘要 | `POST /api/schema/upgrade` | `src/insure_rec_features/actuarial_schema_map/edition_registry.py` `src/insure_rec_features/actuarial_schema_map/contracts.py` `src/insure_rec_features/actuarial_schema_map/service.py` | `tests/test_actuarial_schema_map.py` |
| 跨版本分箱对齐桥 | 对齐车龄/出险/里程跨版本分箱、仅历史折 OOF 编码与 Welford 防除零标准化 | `POST /api/binning/align` | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py` `src/insure_rec_features/binning_compat_bridge/contracts.py` `src/insure_rec_features/binning_compat_bridge/service.py` | `tests/test_binning_compat_bridge.py` |
| 漂移监测与熔断开关 | 计算批次 PSI/JSD 漂移、温度缩放校准降 ECE、OOD 拒识与熔断状态切换 | `POST /api/drift/inspect` | `src/insure_rec_features/drift_circuit_watch/psi_monitor.py` `src/insure_rec_features/drift_circuit_watch/contracts.py` `src/insure_rec_features/drift_circuit_watch/service.py` | `tests/test_drift_circuit_watch.py` |
| 静态群体基线兜底库 | 按地区/车型/险种四级分层回退补全缺失与 OOD 特征并重投影至现行契约 | `POST /api/fallback/resolve` | `src/insure_rec_features/cohort_fallback_bank/cohort_resolver.py` `src/insure_rec_features/cohort_fallback_bank/contracts.py` `src/insure_rec_features/cohort_fallback_bank/service.py` | `tests/test_cohort_fallback_bank.py` |
| 配置摘要特征帧缓存 | 校验派生特征图无环、按契约+分箱摘要检索命中并在升版后清退旧帧重建 | `GET /api/cache/stats` | `src/insure_rec_features/underwrite_feat_cache/frame_cache.py` `src/insure_rec_features/underwrite_feat_cache/contracts.py` `src/insure_rec_features/underwrite_feat_cache/service.py` | `tests/test_underwrite_feat_cache.py` |
| 血缘版本与审计台账 | 持久化特征帧版本血缘、降级标记与升版事件并原子导出 JSON 审计报告 | `GET /api/lineage/report` | `src/insure_rec_features/renewal_lineage_db/lineage_ledger.py` `src/insure_rec_features/renewal_lineage_db/contracts.py` `src/insure_rec_features/renewal_lineage_db/service.py` | `tests/test_renewal_lineage_db.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 版本生效时间窗重叠控制 | 核保契约版本生效时间区间重叠；直觉处理易导致：同一时刻命中两版契约，线上取值随查询顺序随机漂移 | 统一 UTC 半开区间 `[start, end)`，注册与修改前校验交集并抛出冲突 | `src/insure_rec_features/actuarial_schema_map/edition_registry.py:35` | `tests/test_actuarial_schema_map.py::TestActuarialSchemaMap::test_overlapping_effective_window_rejected` |
| 并发更新乐观锁冲突拦截 | 并发修改同一契约分箱边界时陈旧提交覆盖新配置；直觉处理易导致：后到达的旧请求直接覆盖新切点导致线上特征回退 | SQLite WAL 写事务内校验 `lock_version` 乐观锁，旧版本号直接抛出冲突 | `src/insure_rec_features/actuarial_schema_map/edition_registry.py:208` | `tests/test_actuarial_schema_map.py::TestActuarialSchemaMap::test_optimistic_lock_rejects_stale_upgrade` |
| 单趟方差归约与零方差保护 | 高基数保额（1e8+扰动）或零方差切片标准化失真/除零；直觉处理易导致：`E[x^2]-E[x]^2` 灾难性抵消得负方差或 `std=0` 引发除零 NaN | 单趟 Welford 在线归约并将 `eps` 置于 `sqrt(var + eps)` 内部，常数特征输出 0.0 | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py:32` | `tests/test_binning_compat_bridge.py::TestBinningCompatBridge::test_welford_catastrophic_cancellation_and_zero_variance` |
| 时序防穿越与折外隔离 | 全量统计或未来保单样本渗入训练折特征编码；直觉处理易导致：验证集与未来数据改变历史均值、分箱参考分布和目标编码 | 严格截断 `event_ts < train_cutoff_utc` 并按 `fold_id` 执行严格 Out-of-Fold 平滑编码 | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py:109` | `tests/test_binning_compat_bridge.py::TestBinningCompatBridge::test_no_future_or_validation_leakage` |
| 空集与零正样本安全评测 | 全负样本高风险续保桶计算 PR-AUC/NDCG 时除零或准确率虚高；直觉处理易导致：排序指标抛出 `ZeroDivisionError` 或仅凭全猜负类报 100% 准确率 | 返回 `EMPTY_POSITIVE_BUCKET` 状态码、安全置空排序指标并显式输出失真警示 | `src/insure_rec_features/policy_wire_parser/wire_decoder.py:239` | `tests/test_policy_wire_parser.py::TestPolicyWireParser::test_empty_positive_bucket_safe_metrics` |
| 置信度校准与分布外拒识 | 未校准过自信 Logits 盲目放行与 OOD 极端报文高置信误判；直觉处理易导致：物理越界或高马氏距离报文仍以 0.999 置信度进入推荐排序 | 黄金分割温度缩放降低 ECE，结合物理界限与 Z 距离触发显式 `ood_rejected` 并回退群体先验 | `src/insure_rec_features/drift_circuit_watch/psi_monitor.py:81` `src/insure_rec_features/drift_circuit_watch/psi_monitor.py:169` | `tests/test_drift_circuit_watch.py::TestDriftCircuitWatch::test_temperature_scaling_reduces_ece_on_overconfident_logits` `tests/test_drift_circuit_watch.py::TestDriftCircuitWatch::test_synthetic_ood_sample_explicitly_rejected` |
| 小批噪声误熔断与熔断态丢失 | 单次请求寥寥几单算分箱偏移，离散噪声与空箱地板拉爆 PSI 常误熔断，放宽红线又漏掉静默畸变；熔断态仅存内存，进程失败后无法恢复 | 小批次落入 SQLite WAL 持久化滚动窗融合评估，Dirichlet 伪计数向参考分布平滑；熔断状态机落盘跨进程可恢复，开启后须经探测窗连续验稳方可退回常态，迁移联动置信收缩并写血缘审计 | `src/insure_rec_features/drift_circuit_watch/circuit_breaker.py:229` `src/insure_rec_features/drift_circuit_watch/circuit_breaker.py:119` | `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_tiny_noisy_batch_spared_by_insufficient_evidence` `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_circuit_state_survives_process_restart` `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_probe_window_required_before_returning_to_closed` |
| 单条与拼批推理结果一致性 | 短历史序列与长序列混排动态 Padding 拼批后均值被补零稀释；直觉处理易导致：对补零矩阵直接求和取均值导致同一样本拼批输出与单条推理不等 | 逐样本仅在 `valid_length_mask == 1` 位置汇总统计量，彻底隔离动态 Padding | `src/insure_rec_features/policy_wire_parser/wire_decoder.py:76` | `tests/test_policy_wire_parser.py::TestPolicyWireParser::test_batch_invariance_under_heterogeneous_padding` |
| 版本与参数变更缓存自动失效 | 派生特征图成环或上游分箱切点变更后静默复用陈旧缓存帧；直觉处理易导致：死循环崩溃或在契约升版后持续吐出旧版本分箱结果 | 三色 DFS 环检测拦截非法依赖，缓存键绑定契约与分箱双摘要并在升版后自动清退重建 | `src/insure_rec_features/underwrite_feat_cache/frame_cache.py:43` `src/insure_rec_features/underwrite_feat_cache/frame_cache.py:135` | `tests/test_underwrite_feat_cache.py::TestUnderwriteFeatCache::test_cyclic_feature_dag_rejected_with_cycle_path` `tests/test_underwrite_feat_cache.py::TestUnderwriteFeatCache::test_config_upgrade_invalidates_stale_cache_and_rebuilds` |

## 4. 核心不变式与一致性约束

- 跨版本等价不变量：携带相同物理含义的 `v1`（月车龄/公里）与 `v2`（年车龄/万公里）报文在现行契约下对齐后的标准值、分箱与标准化向量完全一致。
- 拼批不变性：`batch=1` 逐条解析与混长短动态 Padding 批量解析对每条样本的序列统计量误差严格 `<= 1e-6`。
- 状态传播守恒：M2 升版后 `lock_version` 单调递增、`config_digest` 与 `binning_digest` 联动更新、M6 旧缓存条目全量失效、M7 血缘记录条数与缓存处置/兜底层级计数严格守恒。
- 降级输出完整性：任意缺失哨兵、超时丢字段或 OOD 越界报文经过 M5 兜底物化后，输出帧不含 `None`、`NaN`、`Inf` 与 `B_MISSING` 桶。

## 5. 运行边界与非目标范围

- 不包含下游深度学习排序模型（如 DeepFM/DIN）的在线神经网络推理引擎，仅产出其前序确定性特征帧与校准置信度。
- 不包含外部消息队列（Kafka/Pulsar）消费者适配器，线上报文通过 CLI 与标准库 HTTP JSON 接口接入。
