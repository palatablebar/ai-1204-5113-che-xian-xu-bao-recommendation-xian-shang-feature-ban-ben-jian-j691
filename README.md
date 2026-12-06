> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 车险续保推荐线上特征版本兼容与缺失降级兜底引擎 (`insure_rec_features`)

纯 Python 3.11 标准库实现（零第三方依赖）的车险续保推荐特征处理后端：接收实时续保特征报文（`v1`/`v2` 混合格式）与核保特征契约版本表，输出完成跨版本分箱对齐、分布漂移监测、OOD 拒识、四级群体基线兜底与配置摘要缓存控制的可追溯模型特征帧。

## 架构与模块划分

系统由 7 个物理隔离的子包组成严格有向无环图（DAG），跨模块仅通过公开契约（`contracts.py`）与门面（`service.py`）通信：

- `policy_wire_parser` (M1)：`v1`/`v2` 实时续保报文展平、哨兵/超时三态掩码、动态 Padding 拼批不变性汇总、空正样本安全排序指标。
- `actuarial_schema_map` (M2)：SQLite WAL 核保契约多版本半开生效区间管理、重叠冲突拦截与 `lock_version` 乐观锁升版。
- `binning_compat_bridge` (M3)：跨版本字段量纲与分箱桥接、仅历史训练折 Out-of-Fold 目标编码（防数据穿越）、Welford 单趟防除零标准化。
- `drift_circuit_watch` (M4)：线上分箱 PSI/JSD 分布漂移监测、温度缩放概率校准（降 ECE）、物理边界与标准化距离 OOD 拒识及熔断开关；小批次经 SQLite WAL 持久化滚动窗融合评估（Dirichlet 伪计数平滑防离散噪声误触），熔断状态机落盘可跨进程恢复，开启后须经探测窗连续验稳方可退回常态，状态迁移联动下游置信收缩并写入血缘审计。
- `cohort_fallback_bank` (M5)：按 `(地区层级, 车型分类, 险种方案)` 四级静态群体基线兜底回退，并将补全特征重投影至现行契约空间。
- `underwrite_feat_cache` (M6)：特征派生计算图环检测、基于「契约版本 + 配置摘要 + 分箱摘要 + 图摘要」的特征帧缓存命中与升版失效清退。
- `renewal_lineage_db` (M7)：SQLite WAL 特征帧血缘版本、降级标记与升版审计事件落账，支持原子 JSON 报告导出。

## 快速运行（零依赖）

### 1. 运行全量单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演练与生产子命令

```bash
# 正常 v1/v2 混合报文演练（验证拼批不变性与二次请求缓存全命中）
PYTHONPATH=src python3 -m insure_rec_features.cli demo

# 脏数据/超时缺失/OOD/全负排序桶/零方差切片降级演练
PYTHONPATH=src python3 -m insure_rec_features.cli degraded

# 对自定义报文文件物化并原子导出血缘审计 JSON 报告
PYTHONPATH=src python3 -m insure_rec_features.cli materialize \
  --input sample_data/renewal_realtime_normal.json \
  --db /tmp/insure_rec.db \
  --report-out /tmp/lineage_audit.json

# 使用乐观锁升级核保契约分箱边界并联动清退旧缓存
PYTHONPATH=src python3 -m insure_rec_features.cli upgrade-schema \
  --db /tmp/insure_rec.db \
  --edition-id ed_v2_2026 \
  --expected-lock 1 \
  --feature vehicle_age_years \
  --edges 0,2,5,9,15
```

### 3. 启动标准库 HTTP 诊断与执行服务

```bash
PYTHONPATH=src python3 -m insure_rec_features.server --host 127.0.0.1 --port 8000
```

核心接口：

- `GET /healthz`：检查服务状态、SQLite WAL 模式与现行生效契约摘要。
- `GET /routes`：列出全部诊断与模块端点。
- `POST /api/features/materialize`：执行 M1→M7 完整特征物化与血缘落账。
- `POST /api/schema/upgrade`：乐观锁升级契约版本（过期锁返回 `409 Conflict`）。
- `POST /api/wire/parse`、`POST /api/wire/metrics`、`POST /api/binning/align`、`POST /api/drift/inspect`、`POST /api/fallback/resolve`、`GET /api/cache/stats`、`GET /api/lineage/report`。

### 4. 容器运行

```bash
docker compose up --build
# 服务默认映射到宿主机 18313 端口 -> 容器 8000 端口
```

## 文档索引

- 契约与算法数学规格：[docs/SPEC.md](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
