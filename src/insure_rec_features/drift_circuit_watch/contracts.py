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


@dataclass(frozen=True)
class DriftThresholds:
    """PSI、OOD 距离与物理越界阈值配置。"""

    psi_warn: float = 0.12
    psi_open: float = 0.25
    ood_z_threshold: float = 4.5
    ood_distance_threshold: float = 6.5
    ece_bins: int = 10
    physical_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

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
