# 架构与核心设计 · 车险续保推荐线上特征版本兼容与缺失降级兜底引擎 (`insure_rec_features`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：以 SQLite WAL 核保契约版本表为核心，串联实时 v1/v2 报文解析、防穿越历史折分箱与 Welford 标准化、PSI 漂移监测与温度校准 OOD 拒识、四级静态群体基线兜底、配置摘要失效缓存及血缘审计台账，输出确定性可追溯的模型特征帧。
- **业务场景**：搜推特征工程与风控策略工程师在车险续保核保契约升级、上游超时缺失及线上流量漂移场景下，验证跨版本特征等价性、缓存失效传播与降级兜底稳定性。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `实时续保报文解析` | 展平 v1/v2 报文、识别空值哨兵与超时字段、验拼批不变性与空正样本排序指标 | `src/insure_rec_features/policy_wire_parser/wire_decoder.py` `src/insure_rec_features/policy_wire_parser/contracts.py` `src/insure_rec_features/policy_wire_parser/service.py` | `tests/test_policy_wire_parser.py` |
| `核保特征契约版本表` | 管理半开生效区间、执行 SQLite WAL 乐观锁升版并签发配置摘要 | `src/insure_rec_features/actuarial_schema_map/edition_registry.py` `src/insure_rec_features/actuarial_schema_map/contracts.py` `src/insure_rec_features/actuarial_schema_map/service.py` | `tests/test_actuarial_schema_map.py` |
| `跨版本分箱对齐桥` | 对齐车龄/出险/里程跨版本分箱、仅历史折 OOF 编码与 Welford 防除零标准化 | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py` `src/insure_rec_features/binning_compat_bridge/contracts.py` `src/insure_rec_features/binning_compat_bridge/service.py` | `tests/test_binning_compat_bridge.py` |
| `漂移监测与熔断开关` | 计算批次 PSI/JSD 漂移、温度缩放校准降 ECE、OOD 拒识与熔断状态切换 | `src/insure_rec_features/drift_circuit_watch/psi_monitor.py` `src/insure_rec_features/drift_circuit_watch/contracts.py` `src/insure_rec_features/drift_circuit_watch/service.py` | `tests/test_drift_circuit_watch.py` |
| `静态群体基线兜底库` | 按地区/车型/险种四级分层回退补全缺失与 OOD 特征并重投影至现行契约 | `src/insure_rec_features/cohort_fallback_bank/cohort_resolver.py` `src/insure_rec_features/cohort_fallback_bank/contracts.py` `src/insure_rec_features/cohort_fallback_bank/service.py` | `tests/test_cohort_fallback_bank.py` |
| `配置摘要特征帧缓存` | 校验派生特征图无环、按契约+分箱摘要检索命中并在升版后清退旧帧重建 | `src/insure_rec_features/underwrite_feat_cache/frame_cache.py` `src/insure_rec_features/underwrite_feat_cache/contracts.py` `src/insure_rec_features/underwrite_feat_cache/service.py` | `tests/test_underwrite_feat_cache.py` |
| `血缘版本与审计台账` | 持久化特征帧版本血缘、降级标记与升版事件并原子导出 JSON 审计报告 | `src/insure_rec_features/renewal_lineage_db/lineage_ledger.py` `src/insure_rec_features/renewal_lineage_db/contracts.py` `src/insure_rec_features/renewal_lineage_db/service.py` | `tests/test_renewal_lineage_db.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 核保契约版本生效时间区间重叠：统一 UTC 半开区间 `[start, end)`，注册与修改前校验交集并抛出冲突 | `src/insure_rec_features/actuarial_schema_map/edition_registry.py:35` | `tests/test_actuarial_schema_map.py::TestActuarialSchemaMap::test_overlapping_effective_window_rejected` |
| INV-02 | 并发修改同一契约分箱边界时陈旧提交覆盖新配置：SQLite WAL 写事务内校验 `lock_version` 乐观锁，旧版本号直接抛出冲突 | `src/insure_rec_features/actuarial_schema_map/edition_registry.py:208` | `tests/test_actuarial_schema_map.py::TestActuarialSchemaMap::test_optimistic_lock_rejects_stale_upgrade` |
| INV-03 | 高基数保额（1e8+扰动）或零方差切片标准化失真/除零：单趟 Welford 在线归约并将 `eps` 置于 `sqrt(var + eps)` 内部，常数特征输出 0.0 | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py:32` | `tests/test_binning_compat_bridge.py::TestBinningCompatBridge::test_welford_catastrophic_cancellation_and_zero_variance` |
| INV-04 | 全量统计或未来保单样本渗入训练折特征编码：严格截断 `event_ts < train_cutoff_utc` 并按 `fold_id` 执行严格 Out-of-Fold 平滑编码 | `src/insure_rec_features/binning_compat_bridge/binning_aligner.py:109` | `tests/test_binning_compat_bridge.py::TestBinningCompatBridge::test_no_future_or_validation_leakage` |
| INV-05 | 全负样本高风险续保桶计算 PR-AUC/NDCG 时除零或准确率虚高：返回 `EMPTY_POSITIVE_BUCKET` 状态码、安全置空排序指标并显式输出失真警示 | `src/insure_rec_features/policy_wire_parser/wire_decoder.py:239` | `tests/test_policy_wire_parser.py::TestPolicyWireParser::test_empty_positive_bucket_safe_metrics` |
| INV-06 | 未校准过自信 Logits 盲目放行与 OOD 极端报文高置信误判：黄金分割温度缩放降低 ECE，结合物理界限与 Z 距离触发显式 `ood_rejected` 并回退群体先验 | `src/insure_rec_features/drift_circuit_watch/psi_monitor.py:81` `src/insure_rec_features/drift_circuit_watch/psi_monitor.py:169` | `tests/test_drift_circuit_watch.py::TestDriftCircuitWatch::test_temperature_scaling_reduces_ece_on_overconfident_logits` `tests/test_drift_circuit_watch.py::TestDriftCircuitWatch::test_synthetic_ood_sample_explicitly_rejected` |
| INV-07 | 短历史序列与长序列混排动态 Padding 拼批后均值被补零稀释：逐样本仅在 `valid_length_mask == 1` 位置汇总统计量，彻底隔离动态 Padding | `src/insure_rec_features/policy_wire_parser/wire_decoder.py:76` | `tests/test_policy_wire_parser.py::TestPolicyWireParser::test_batch_invariance_under_heterogeneous_padding` |
| INV-08 | 派生特征图成环或上游分箱切点变更后静默复用陈旧缓存帧：三色 DFS 环检测拦截非法依赖，缓存键绑定契约与分箱双摘要并在升版后自动清退重建 | `src/insure_rec_features/underwrite_feat_cache/frame_cache.py:43` `src/insure_rec_features/underwrite_feat_cache/frame_cache.py:135` | `tests/test_underwrite_feat_cache.py::TestUnderwriteFeatCache::test_cyclic_feature_dag_rejected_with_cycle_path` `tests/test_underwrite_feat_cache.py::TestUnderwriteFeatCache::test_config_upgrade_invalidates_stale_cache_and_rebuilds` |
| INV-09 | 小批次分箱偏移离散噪声误熔断、熔断态进程内丢失、熔断后单次请求即回常态：小批样本落入 SQLite WAL 持久化滚动窗并以 Dirichlet 伪计数平滑评估，熔断状态机落盘可跨进程恢复，开启后须经探测窗连续验稳方可退回常态，迁移联动下游置信收缩并写血缘审计事件 | `src/insure_rec_features/drift_circuit_watch/circuit_breaker.py:229` `src/insure_rec_features/drift_circuit_watch/circuit_breaker.py:119` | `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_tiny_noisy_batch_spared_by_insufficient_evidence` `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_circuit_state_survives_process_restart` `tests/test_drift_rolling_circuit.py::TestPersistentRollingCircuit::test_probe_window_required_before_returning_to_closed` |
