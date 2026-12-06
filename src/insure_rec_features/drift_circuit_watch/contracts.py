"""M4 分布漂移监测、温度校准与 OOD 熔断公开数据契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class CircuitState(str, Enum):
    """特征链路熔断降级状态。"""

    CLOSED = "CLOSED"
    HALF_OPEN_DEGRADED = "HALF_OPEN_DEGRADED"
    OPEN_FALLBACK = "OPEN_FALLBACK"


class CircuitEvaluationMode(str, Enum):
    """持久化熔断器单次评估采用的证据模式。"""

    SINGLE_BATCH = "SINGLE_BATCH"  # 单批样本充足，直接按本批分布评估
    ROLLING_WINDOW = "ROLLING_WINDOW"  # 单批样本不足，融合持久化滚动窗分布评估
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"  # 证据不足，维持原熔断态不变


@dataclass(frozen=True)
class DriftThresholds:
    """PSI、OOD 距离、物理越界与持久化滚动窗熔断阈值配置。"""

    psi_warn: float = 0.12
    psi_open: float = 0.25
    ood_z_threshold: float = 4.5
    ood_distance_threshold: float = 6.5
    ece_bins: int = 10
    physical_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    min_batch_samples: int = 8
    rolling_window_batches: int = 8
    min_window_samples: int = 16
    probe_stable_required: int = 2
    probe_confidence_shrink: float = 0.3
    window_smoothing_prior: float = 12.0

    @classmethod
    def from_policy(cls, raw: Mapping[str, Any]) -> "DriftThresholds":
        bounds = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in (raw.get("physical_bounds") or {}).items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }
        return cls(
            psi_warn=float(raw.get("psi_warn", 0.12)),
            psi_open=float(raw.get("psi_open", 0.25)),
            ood_z_threshold=float(raw.get("ood_z_threshold", 4.5)),
            ood_distance_threshold=float(raw.get("ood_distance_threshold", 6.5)),
            ece_bins=int(raw.get("ece_bins", 10)),
            physical_bounds=bounds,
            min_batch_samples=max(1, int(raw.get("min_batch_samples", 8))),
            rolling_window_batches=max(1, int(raw.get("rolling_window_batches", 8))),
            min_window_samples=max(1, int(raw.get("min_window_samples", 16))),
            probe_stable_required=max(1, int(raw.get("probe_stable_required", 2))),
            probe_confidence_shrink=min(
                1.0, max(0.0, float(raw.get("probe_confidence_shrink", 0.3)))
            ),
            window_smoothing_prior=max(
                0.0, float(raw.get("window_smoothing_prior", 12.0))
            ),
        )


@dataclass(frozen=True)
class CalibrationSummary:
    """温度缩放校准结果及校准前后 ECE/NLL 对比。"""

    temperature: float
    raw_ece: float
    calibrated_ece: float
    raw_nll: float
    calibrated_nll: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "raw_ece": self.raw_ece,
            "calibrated_ece": self.calibrated_ece,
            "raw_nll": self.raw_nll,
            "calibrated_nll": self.calibrated_nll,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class FeatureDriftMetric:
    """单特征的 PSI 与 JS 散度指标。"""

    feature_name: str
    psi: float
    js_divergence: float
    status: CircuitState
    live_distribution: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "psi": self.psi,
            "js_divergence": self.js_divergence,
            "status": self.status.value,
            "live_distribution": dict(self.live_distribution),
        }


@dataclass(frozen=True)
class FrameCircuitVerdict:
    """单条续保特征帧的 OOD 拒识、校准置信度与熔断判决。"""

    policy_id: str
    circuit_state: CircuitState
    ood_rejected: bool
    ood_distance: float
    max_abs_z: float
    raw_confidence: float | None
    calibrated_confidence: float | None
    flagged_features: tuple[str, ...]
    ood_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "circuit_state": self.circuit_state.value,
            "ood_rejected": self.ood_rejected,
            "ood_distance": self.ood_distance,
            "max_abs_z": self.max_abs_z,
            "raw_confidence": self.raw_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "flagged_features": list(self.flagged_features),
            "ood_reasons": list(self.ood_reasons),
        }


@dataclass(frozen=True)
class BatchDriftReport:
    """批次级分布漂移、特征熔断集合与逐样本 OOD 裁决汇总。"""

    edition_id: str
    config_digest: str
    overall_state: CircuitState
    max_psi: float
    tripped_features: tuple[str, ...]
    feature_metrics: dict[str, FeatureDriftMetric]
    frame_verdicts: dict[str, FrameCircuitVerdict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "config_digest": self.config_digest,
            "overall_state": self.overall_state.value,
            "max_psi": self.max_psi,
            "tripped_features": list(self.tripped_features),
            "feature_metrics": {k: v.to_dict() for k, v in self.feature_metrics.items()},
            "frame_verdicts": {k: v.to_dict() for k, v in self.frame_verdicts.items()},
        }


@dataclass(frozen=True)
class CircuitSnapshot:
    """持久化漂移熔断器状态快照，跨进程重启后可精确恢复。"""

    circuit_key: str
    state: CircuitState
    probe_stable_count: int
    probe_stable_required: int
    tripped_features: tuple[str, ...]
    last_max_psi: float
    state_version: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_key": self.circuit_key,
            "state": self.state.value,
            "probe_stable_count": self.probe_stable_count,
            "probe_stable_required": self.probe_stable_required,
            "tripped_features": list(self.tripped_features),
            "last_max_psi": self.last_max_psi,
            "state_version": self.state_version,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class CircuitTransition:
    """熔断状态迁移记录，联动下游置信收缩并写入血缘审计事件。"""

    circuit_key: str
    from_state: CircuitState
    to_state: CircuitState
    reason: str
    max_psi: float
    tripped_features: tuple[str, ...]
    state_version: int
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_key": self.circuit_key,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "reason": self.reason,
            "max_psi": self.max_psi,
            "tripped_features": list(self.tripped_features),
            "state_version": self.state_version,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class PersistentCircuitReport:
    """融合持久化滚动窗熔断状态机后的批次漂移评估完整回执。"""

    circuit: CircuitSnapshot
    transition: CircuitTransition | None
    evaluation_mode: CircuitEvaluationMode
    effective_sample_count: int
    window_batch_count: int
    batch_report: BatchDriftReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit": self.circuit.to_dict(),
            "transition": self.transition.to_dict() if self.transition is not None else None,
            "evaluation_mode": self.evaluation_mode.value,
            "effective_sample_count": self.effective_sample_count,
            "window_batch_count": self.window_batch_count,
            "batch_report": self.batch_report.to_dict(),
        }
