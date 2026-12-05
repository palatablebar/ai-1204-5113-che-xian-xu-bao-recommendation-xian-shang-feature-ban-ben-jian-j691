"""M4 分布漂移监测与 OOD 熔断公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.drift_circuit_watch.contracts import (
    BatchDriftReport,
    CalibrationSummary,
    DriftThresholds,
    FrameCircuitVerdict,
)
from insure_rec_features.drift_circuit_watch.psi_monitor import (
    evaluate_batch_drift,
    evaluate_frame_ood_and_circuit,
    fit_temperature_scaler,
)


class DriftCircuitWatchService:
    """负责温度缩放概率校准、批次 PSI 漂移监控与单条 OOD 异常拒识。"""

    def __init__(self, thresholds: DriftThresholds | None = None) -> None:
        self.thresholds = thresholds or DriftThresholds()

    @classmethod
    def from_policy(cls, policy_config: Mapping[str, Any]) -> "DriftCircuitWatchService":
        raw = policy_config.get("drift_thresholds") or {}
        return cls(DriftThresholds.from_policy(raw))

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
