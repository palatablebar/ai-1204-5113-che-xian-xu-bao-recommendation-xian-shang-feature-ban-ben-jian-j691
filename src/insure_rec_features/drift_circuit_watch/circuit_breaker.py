"""M4 持久化滚动窗漂移熔断器。

针对"单次请求寥寥几单算分箱偏移"的两类失效模式：

- 小批波动误熔断：单批样本数低于 ``min_batch_samples`` 时不再凭本批分布定夺，
  分箱计数落入 SQLite WAL 持久化滚动窗，融合最近 ``rolling_window_batches`` 批
  观察后再评估 PSI/JSD，离散噪声被窗口稀释；窗口样本仍不足
  ``min_window_samples`` 时判为证据不足，维持原熔断态不变。
- 熔断态进程内丢失：熔断状态机（CLOSED -> OPEN_FALLBACK -> HALF_OPEN_DEGRADED
  探测 -> CLOSED）持久化于 WAL 表 ``drift_circuit_state``，进程重启/失败后
  可精确恢复；熔断开启后必须连续 ``probe_stable_required`` 次稳定评估方可
  退回常态，每次状态迁移在同一写事务内追加血缘审计事件。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Sequence
import uuid

from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore
from insure_rec_features.drift_circuit_watch.contracts import (
    CircuitEvaluationMode,
    CircuitSnapshot,
    CircuitState,
    CircuitTransition,
    DriftThresholds,
)
from insure_rec_features.drift_circuit_watch.psi_monitor import compute_psi_and_jsd


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class WindowFeatureMetric:
    """滚动窗/单批有效分布上的单特征 PSI 与 JS 散度指标。"""

    feature_name: str
    psi: float
    js_divergence: float
    live_distribution: dict[str, float]


@dataclass(frozen=True)
class CircuitEvaluation:
    """持久化熔断器单次评估结果（状态机推进 + 有效分布指标）。"""

    snapshot: CircuitSnapshot
    transition: CircuitTransition | None
    mode: CircuitEvaluationMode
    effective_sample_count: int
    window_batch_count: int
    max_psi: float
    feature_metrics: dict[str, WindowFeatureMetric]
    warned_features: tuple[str, ...]


def count_batch_bins(
    frames: Sequence[AlignedFeatureFrame],
    artifact: BinningArtifact,
) -> dict[str, dict[str, int]]:
    """统计批次内各分箱特征的分箱标签计数（缺失归入 B_MISSING）。"""
    counts: dict[str, dict[str, int]] = {
        feat: {} for feat in artifact.reference_bin_distributions
    }
    for frame in frames:
        for feat in counts:
            label = frame.bin_indices.get(feat, "B_MISSING")
            counts[feat][label] = counts[feat].get(label, 0) + 1
    return counts


def metrics_from_counts(
    counts: dict[str, dict[str, int]],
    artifact: BinningArtifact,
    smoothing_prior: float = 0.0,
) -> dict[str, WindowFeatureMetric]:
    """由分箱计数计算各特征相对参考分布的 PSI/JSD 与实时分布。

    ``smoothing_prior`` 为向参考分布收缩的 Dirichlet 伪计数（等效先验样本数）：
    小样本下实时分布以参考分布为主导，离散噪声与空箱地板不再拉爆 PSI；
    随着滚动窗累积真实样本，持续畸变逐渐主导分子并越线熔断。
    """
    m_prior = max(0.0, float(smoothing_prior))
    metrics: dict[str, WindowFeatureMetric] = {}
    for feat, ref_dist in sorted(artifact.reference_bin_distributions.items()):
        feat_counts = counts.get(feat, {})
        total = sum(feat_counts.values())
        denom = total + m_prior
        live_dist: dict[str, float] = {}
        if denom > 0:
            for label in ref_dist:
                pseudo = m_prior * float(ref_dist[label])
                live_dist[label] = round((feat_counts.get(label, 0) + pseudo) / denom, 8)
            for label, cnt in feat_counts.items():
                if label not in live_dist:
                    live_dist[label] = round(cnt / denom, 8)
        else:
            for label in ref_dist:
                live_dist[label] = 0.0
        psi, jsd = compute_psi_and_jsd(ref_dist, live_dist) if total > 0 else (0.0, 0.0)
        metrics[feat] = WindowFeatureMetric(
            feature_name=feat,
            psi=round(psi, 6),
            js_divergence=round(jsd, 6),
            live_distribution=live_dist,
        )
    return metrics


def advance_circuit_state(
    state: CircuitState,
    probe_stable_count: int,
    tripped_features: tuple[str, ...],
    max_psi: float,
    trip_candidates: tuple[str, ...],
    thresholds: DriftThresholds,
) -> tuple[CircuitState, int, tuple[str, ...], str | None]:
    """熔断状态机纯函数：返回 (新状态, 探测计数, 熔断特征集, 迁移原因|None)。

    - CLOSED：任一特征 PSI 越红线即熔断开启。
    - OPEN_FALLBACK：漂移持续则保持；首次低于告警线进入探测窗（不计迁移
      仅当状态真正变化）；告警线附近徘徊则保持开启并重置探测计数。
    - HALF_OPEN_DEGRADED（探测窗）：连续 ``probe_stable_required`` 次稳定
      评估方退回常态；期间任何一次越红线立即回退开启并清零探测计数。
    """
    required = thresholds.probe_stable_required
    if state == CircuitState.CLOSED:
        if trip_candidates:
            return (
                CircuitState.OPEN_FALLBACK,
                0,
                trip_candidates,
                f"psi_open_exceeded:max_psi={max_psi:.6f}>={thresholds.psi_open}",
            )
        return CircuitState.CLOSED, 0, (), None

    if state == CircuitState.OPEN_FALLBACK:
        if max_psi >= thresholds.psi_open:
            return CircuitState.OPEN_FALLBACK, 0, trip_candidates or tripped_features, None
        if max_psi < thresholds.psi_warn:
            if required <= 1:
                return (
                    CircuitState.CLOSED,
                    0,
                    (),
                    f"probe_stable_recovered:max_psi={max_psi:.6f}<{thresholds.psi_warn}",
                )
            return (
                CircuitState.HALF_OPEN_DEGRADED,
                1,
                (),
                f"probe_window_started:max_psi={max_psi:.6f}<{thresholds.psi_warn}",
            )
        return CircuitState.OPEN_FALLBACK, 0, tripped_features, None

    # HALF_OPEN_DEGRADED 探测窗
    if max_psi >= thresholds.psi_open:
        return (
            CircuitState.OPEN_FALLBACK,
            0,
            trip_candidates or tripped_features,
            f"probe_relapsed:max_psi={max_psi:.6f}>={thresholds.psi_open}",
        )
    if max_psi < thresholds.psi_warn:
        probes = probe_stable_count + 1
        if probes >= required:
            return (
                CircuitState.CLOSED,
                0,
                (),
                f"probe_stable_recovered:streak={probes}>={required}",
            )
        return CircuitState.HALF_OPEN_DEGRADED, probes, (), None
    # 探测期出现告警级波动：保持探测态但清零连续稳定计数
    return CircuitState.HALF_OPEN_DEGRADED, 0, (), None


class PersistentRollingCircuitBreaker:
    """基于 SQLite WAL 的持久化滚动窗漂移熔断器，跨进程可恢复。"""

    def __init__(self, store: FeatureWalStore, thresholds: DriftThresholds) -> None:
        self.store = store
        self.thresholds = thresholds

    def _row_to_snapshot(self, row) -> CircuitSnapshot:
        return CircuitSnapshot(
            circuit_key=str(row["circuit_key"]),
            state=CircuitState(str(row["state"])),
            probe_stable_count=int(row["probe_stable_count"]),
            probe_stable_required=self.thresholds.probe_stable_required,
            tripped_features=tuple(json.loads(row["tripped_features_json"])),
            last_max_psi=float(row["last_max_psi"]),
            state_version=int(row["state_version"]),
            updated_at=str(row["updated_at"]),
        )

    def _default_snapshot(self, circuit_key: str) -> CircuitSnapshot:
        return CircuitSnapshot(
            circuit_key=circuit_key,
            state=CircuitState.CLOSED,
            probe_stable_count=0,
            probe_stable_required=self.thresholds.probe_stable_required,
            tripped_features=(),
            last_max_psi=0.0,
            state_version=0,
            updated_at="",
        )

    def load_snapshot(self, circuit_key: str) -> CircuitSnapshot:
        """读取持久化熔断状态；无记录时返回 CLOSED 初始快照。"""
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM drift_circuit_state WHERE circuit_key = ?",
                (circuit_key,),
            ).fetchone()
        if row is None:
            return self._default_snapshot(circuit_key)
        return self._row_to_snapshot(row)

    def evaluate(
        self,
        circuit_key: str,
        frames: Sequence[AlignedFeatureFrame],
        artifact: BinningArtifact,
        recorded_at: str | None = None,
    ) -> CircuitEvaluation:
        """落窗、按证据充分性选择评估模式并推进持久化熔断状态机。"""
        ts = recorded_at or _utc_now()
        n = len(frames)
        if n == 0:
            return CircuitEvaluation(
                snapshot=self.load_snapshot(circuit_key),
                transition=None,
                mode=CircuitEvaluationMode.INSUFFICIENT_EVIDENCE,
                effective_sample_count=0,
                window_batch_count=0,
                max_psi=0.0,
                feature_metrics={},
                warned_features=(),
            )

        th = self.thresholds
        batch_counts = count_batch_bins(frames, artifact)
        batch_metrics = metrics_from_counts(
            batch_counts, artifact, smoothing_prior=th.window_smoothing_prior
        )

        with self.store.write_transaction() as conn:
            seq = int(
                conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq "
                    "FROM drift_rolling_observations WHERE circuit_key = ?",
                    (circuit_key,),
                ).fetchone()["next_seq"]
            )
            for feat in sorted(batch_counts):
                for label, cnt in sorted(batch_counts[feat].items()):
                    if cnt <= 0:
                        continue
                    conn.execute(
                        """
                        INSERT INTO drift_rolling_observations (
                            circuit_key, seq, feature_name, bin_label,
                            sample_count, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (circuit_key, seq, feat, label, int(cnt), ts),
                    )
            # 滚动窗只保留最近 rolling_window_batches 批观察
            conn.execute(
                "DELETE FROM drift_rolling_observations WHERE circuit_key = ? AND seq <= ?",
                (circuit_key, seq - th.rolling_window_batches),
            )
            window_batch_count = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT seq) AS c FROM drift_rolling_observations "
                    "WHERE circuit_key = ?",
                    (circuit_key,),
                ).fetchone()["c"]
            )

            if n >= th.min_batch_samples:
                mode = CircuitEvaluationMode.SINGLE_BATCH
                eff_metrics = batch_metrics
                eff_n = n
            else:
                rows = conn.execute(
                    """
                    SELECT feature_name, bin_label, SUM(sample_count) AS cnt
                    FROM drift_rolling_observations
                    WHERE circuit_key = ?
                    GROUP BY feature_name, bin_label
                    """,
                    (circuit_key,),
                ).fetchall()
                window_counts: dict[str, dict[str, int]] = {}
                feature_totals: dict[str, int] = {}
                for r in rows:
                    cnt = int(r["cnt"])
                    feat = str(r["feature_name"])
                    window_counts.setdefault(feat, {})[str(r["bin_label"])] = cnt
                    feature_totals[feat] = feature_totals.get(feat, 0) + cnt
                # 每个特征对每条样本各记一次，窗口样本数取特征计数的最大者
                window_n = max(feature_totals.values(), default=0)
                if window_n >= th.min_window_samples:
                    mode = CircuitEvaluationMode.ROLLING_WINDOW
                    eff_metrics = metrics_from_counts(
                        window_counts,
                        artifact,
                        smoothing_prior=th.window_smoothing_prior,
                    )
                    eff_n = window_n
                else:
                    mode = CircuitEvaluationMode.INSUFFICIENT_EVIDENCE
                    eff_metrics = batch_metrics
                    eff_n = n

            state_row = conn.execute(
                "SELECT * FROM drift_circuit_state WHERE circuit_key = ?",
                (circuit_key,),
            ).fetchone()
            prev = (
                self._row_to_snapshot(state_row)
                if state_row is not None
                else self._default_snapshot(circuit_key)
            )
            prev_transition_at = (
                str(state_row["last_transition_at"])
                if state_row is not None and state_row["last_transition_at"]
                else None
            )

            if mode == CircuitEvaluationMode.INSUFFICIENT_EVIDENCE:
                # 证据不足：不推进状态机，仅保留滚动窗观察，原熔断态原样恢复
                max_psi = max((m.psi for m in batch_metrics.values()), default=0.0)
                return CircuitEvaluation(
                    snapshot=prev,
                    transition=None,
                    mode=mode,
                    effective_sample_count=eff_n,
                    window_batch_count=window_batch_count,
                    max_psi=round(max_psi, 6),
                    feature_metrics=eff_metrics,
                    warned_features=(),
                )

            max_psi = max((m.psi for m in eff_metrics.values()), default=0.0)
            trip_candidates = tuple(
                sorted(f for f, m in eff_metrics.items() if m.psi >= th.psi_open)
            )
            warned = tuple(
                sorted(
                    f
                    for f, m in eff_metrics.items()
                    if th.psi_warn <= m.psi < th.psi_open
                )
            )

            new_state, new_probes, new_tripped, reason = advance_circuit_state(
                state=prev.state,
                probe_stable_count=prev.probe_stable_count,
                tripped_features=prev.tripped_features,
                max_psi=max_psi,
                trip_candidates=trip_candidates,
                thresholds=th,
            )

            transition: CircuitTransition | None = None
            state_version = prev.state_version
            last_transition_at = prev_transition_at
            if reason is not None:
                state_version += 1
                last_transition_at = ts
                transition = CircuitTransition(
                    circuit_key=circuit_key,
                    from_state=prev.state,
                    to_state=new_state,
                    reason=reason,
                    max_psi=round(max_psi, 6),
                    tripped_features=new_tripped,
                    state_version=state_version,
                    recorded_at=ts,
                )
                detail = {
                    "circuit_key": circuit_key,
                    "from_state": prev.state.value,
                    "to_state": new_state.value,
                    "reason": reason,
                    "max_psi": round(max_psi, 6),
                    "tripped_features": list(new_tripped),
                    "probe_stable_count": new_probes,
                    "probe_stable_required": th.probe_stable_required,
                    "evaluation_mode": mode.value,
                    "effective_sample_count": eff_n,
                    "state_version": state_version,
                }
                conn.execute(
                    """
                    INSERT INTO edition_audit_events (
                        event_id, event_type, edition_id, detail_json, recorded_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        f"evt_{uuid.uuid4().hex[:16]}",
                        "CIRCUIT_STATE_TRANSITION",
                        circuit_key.split(":", 1)[0],
                        json.dumps(detail, ensure_ascii=False, sort_keys=True),
                        ts,
                    ),
                )

            conn.execute(
                """
                INSERT INTO drift_circuit_state (
                    circuit_key, state, probe_stable_count, tripped_features_json,
                    last_max_psi, state_version, last_transition_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(circuit_key) DO UPDATE SET
                    state = excluded.state,
                    probe_stable_count = excluded.probe_stable_count,
                    tripped_features_json = excluded.tripped_features_json,
                    last_max_psi = excluded.last_max_psi,
                    state_version = excluded.state_version,
                    last_transition_at = excluded.last_transition_at,
                    updated_at = excluded.updated_at
                """,
                (
                    circuit_key,
                    new_state.value,
                    new_probes,
                    json.dumps(list(new_tripped), ensure_ascii=False),
                    round(max_psi, 6),
                    state_version,
                    last_transition_at,
                    ts,
                ),
            )

        snapshot = CircuitSnapshot(
            circuit_key=circuit_key,
            state=new_state,
            probe_stable_count=new_probes,
            probe_stable_required=th.probe_stable_required,
            tripped_features=new_tripped,
            last_max_psi=round(max_psi, 6),
            state_version=state_version,
            updated_at=ts,
        )
        return CircuitEvaluation(
            snapshot=snapshot,
            transition=transition,
            mode=mode,
            effective_sample_count=eff_n,
            window_batch_count=window_batch_count,
            max_psi=round(max_psi, 6),
            feature_metrics=eff_metrics,
            warned_features=warned,
        )
