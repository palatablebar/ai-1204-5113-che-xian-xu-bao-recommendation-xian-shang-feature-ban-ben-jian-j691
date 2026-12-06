"""M4 分布漂移监测与 OOD 熔断公开服务门面。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore
from insure_rec_features.drift_circuit_watch.circuit_breaker import (
    PersistentRollingCircuitBreaker,
)
from insure_rec_features.drift_circuit_watch.contracts import (
    BatchDriftReport,
    CalibrationSummary,
    CircuitSnapshot,
    CircuitState,
    DriftThresholds,
    FeatureDriftMetric,
    FrameCircuitVerdict,
    PersistentCircuitReport,
)
from insure_rec_features.drift_circuit_watch.psi_monitor import (
    evaluate_batch_drift,
    evaluate_frame_ood_and_circuit,
    fit_temperature_scaler,
)


class DriftCircuitWatchService:
    """负责温度缩放概率校准、批次 PSI 漂移监控、单条 OOD 拒识与持久化滚动窗熔断。"""

    def __init__(
        self,
        thresholds: DriftThresholds | None = None,
        store: FeatureWalStore | None = None,
    ) -> None:
        self.thresholds = thresholds or DriftThresholds()
        self._breaker = (
            PersistentRollingCircuitBreaker(store=store, thresholds=self.thresholds)
            if store is not None
            else None
        )

    @classmethod
    def from_policy(
        cls,
        policy_config: Mapping[str, Any],
        store: FeatureWalStore | None = None,
    ) -> "DriftCircuitWatchService":
        raw = policy_config.get("drift_thresholds") or {}
        return cls(DriftThresholds.from_policy(raw), store=store)

    @property
    def supports_persistent_circuit(self) -> bool:
        return self._breaker is not None

    def calibrate_temperature(
        self,
        logits: Sequence[float],
        labels: Sequence[int],
    ) -> CalibrationSummary:
        return fit_temperature_scaler(
            logits=logits,
            labels=labels,
            ece_bins=self.thresholds.ece_bins,
        )

    def inspect_batch(
        self,
        frames: Sequence[AlignedFeatureFrame],
        artifact: BinningArtifact,
        temperature: float = 1.0,
    ) -> BatchDriftReport:
        return evaluate_batch_drift(
            frames=frames,
            artifact=artifact,
            thresholds=self.thresholds,
            temperature=temperature,
        )

    def inspect_single_frame(
        self,
        frame: AlignedFeatureFrame,
        temperature: float = 1.0,
        tripped_features: Sequence[str] = (),
    ) -> FrameCircuitVerdict:
        return evaluate_frame_ood_and_circuit(
            frame=frame,
            thresholds=self.thresholds,
            temperature=temperature,
            tripped_features=frozenset(tripped_features),
        )

    def circuit_snapshot(self, circuit_key: str) -> CircuitSnapshot:
        """读取持久化熔断状态快照（跨进程重启后用于恢复原熔断态）。"""
        if self._breaker is None:
            raise RuntimeError("DriftCircuitWatchService 未绑定 FeatureWalStore，无法读取持久化熔断状态")
        return self._breaker.load_snapshot(circuit_key)

    def _enforce_persistent_state(
        self,
        verdict: FrameCircuitVerdict,
        state: CircuitState,
        frame: AlignedFeatureFrame,
    ) -> FrameCircuitVerdict:
        """把持久化熔断态投影到单条裁决：开启态强制降级，探测态联动置信收缩。"""
        if state == CircuitState.OPEN_FALLBACK and verdict.circuit_state != CircuitState.OPEN_FALLBACK:
            return replace(verdict, circuit_state=CircuitState.OPEN_FALLBACK)
        if state == CircuitState.HALF_OPEN_DEGRADED and verdict.circuit_state == CircuitState.CLOSED:
            alpha = min(max(self.thresholds.probe_confidence_shrink, 0.0), 1.0)
            contracted = verdict.calibrated_confidence
            if contracted is not None:
                contracted = round(
                    (1.0 - alpha) * contracted + alpha * frame.cohort_oof_prior,
                    6,
                )
            return replace(
                verdict,
                circuit_state=CircuitState.HALF_OPEN_DEGRADED,
                calibrated_confidence=contracted,
            )
        return verdict

    def inspect_batch_persistent(
        self,
        frames: Sequence[AlignedFeatureFrame],
        artifact: BinningArtifact,
        circuit_key: str,
        temperature: float = 1.0,
    ) -> PersistentCircuitReport:
        """融合持久化滚动窗熔断状态机的批次漂移评估。

        小批次不凭本批分箱偏移定夺，而是落入持久化滚动窗稀释离散噪声；
        熔断开启后须经探测窗连续验稳方可退回常态；熔断态与迁移全程落盘。
        """
        if self._breaker is None:
            raise RuntimeError("DriftCircuitWatchService 未绑定 FeatureWalStore，无法执行持久化熔断评估")
        evaluation = self._breaker.evaluate(
            circuit_key=circuit_key,
            frames=frames,
            artifact=artifact,
        )
        snap = evaluation.snapshot
        tripped = frozenset(snap.tripped_features)

        verdicts: dict[str, FrameCircuitVerdict] = {}
        any_ood = False
        any_missing = False
        for frame in frames:
            verdict = evaluate_frame_ood_and_circuit(
                frame=frame,
                thresholds=self.thresholds,
                temperature=temperature,
                tripped_features=tripped,
            )
            verdict = self._enforce_persistent_state(verdict, snap.state, frame)
            verdicts[frame.policy_id] = verdict
            if verdict.ood_rejected:
                any_ood = True
            if frame.missing_fields:
                any_missing = True

        warned = set(evaluation.warned_features)
        feature_metrics: dict[str, FeatureDriftMetric] = {}
        for feat, metric in evaluation.feature_metrics.items():
            if feat in tripped:
                f_state = CircuitState.OPEN_FALLBACK
            elif feat in warned:
                f_state = CircuitState.HALF_OPEN_DEGRADED
            else:
                f_state = CircuitState.CLOSED
            feature_metrics[feat] = FeatureDriftMetric(
                feature_name=feat,
                psi=metric.psi,
                js_divergence=metric.js_divergence,
                status=f_state,
                live_distribution=metric.live_distribution,
            )

        if snap.state == CircuitState.OPEN_FALLBACK or any_ood:
            overall = CircuitState.OPEN_FALLBACK
        elif snap.state == CircuitState.HALF_OPEN_DEGRADED or warned or any_missing:
            overall = CircuitState.HALF_OPEN_DEGRADED
        else:
            overall = CircuitState.CLOSED

        report = BatchDriftReport(
            edition_id=artifact.edition_id,
            config_digest=artifact.config_digest,
            overall_state=overall,
            max_psi=evaluation.max_psi,
            tripped_features=tuple(sorted(tripped)),
            feature_metrics=feature_metrics,
            frame_verdicts=verdicts,
        )
        return PersistentCircuitReport(
            circuit=snap,
            transition=evaluation.transition,
            evaluation_mode=evaluation.mode,
            effective_sample_count=evaluation.effective_sample_count,
            window_batch_count=evaluation.window_batch_count,
            batch_report=report,
        )
