"""M5 静态群体基线分层兜底引擎公开契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class FallbackLevel(str, Enum):
    """分层静态群体基线命中层级。"""

    L0_NONE = "L0_NONE"
    L1_EXACT_COHORT = "L1_EXACT_COHORT"
    L2_REGION_VEHICLE = "L2_REGION_VEHICLE"
    L3_VEHICLE_CLASS = "L3_VEHICLE_CLASS"
    L4_GLOBAL_PRIOR = "L4_GLOBAL_PRIOR"


@dataclass(frozen=True)
class CohortBaselineProfile:
    """按地区层级、车型分类与险种方案定义的静态核保群体基线。"""

    region_tier: str
    vehicle_class: str
    coverage_plan: str
    values: dict[str, float]
    renewal_prior: float

    @property
    def cohort_key(self) -> str:
        return f"{self.region_tier}|{self.vehicle_class}|{self.coverage_plan}"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CohortBaselineProfile":
        return cls(
            region_tier=str(raw.get("region_tier", "*")),
            vehicle_class=str(raw.get("vehicle_class", "*")),
            coverage_plan=str(raw.get("coverage_plan", "*")),
            values={str(k): float(v) for k, v in (raw.get("values") or {}).items()},
            renewal_prior=float(raw.get("renewal_prior", 0.65)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_key": self.cohort_key,
            "region_tier": self.region_tier,
            "vehicle_class": self.vehicle_class,
            "coverage_plan": self.coverage_plan,
            "values": dict(self.values),
            "renewal_prior": self.renewal_prior,
        }


@dataclass(frozen=True)
class MaterializedFeatureFrame:
    """完成跨版本分箱对齐、漂移熔断与群体兜底补全后的最终模型特征帧。"""

    policy_id: str
    wire_version: str
    edition_id: str
    schema_version: str
    config_digest: str
    binning_digest: str
    circuit_state: str
    ood_rejected: bool
    fallback_level: FallbackLevel
    matched_cohort_key: str
    fallback_fields: tuple[str, ...]
    canonical_values: dict[str, float]
    bin_indices: dict[str, str]
    standardized_values: dict[str, float]
    effective_renewal_confidence: float
    history_summary: dict[str, float]
    provenance_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "wire_version": self.wire_version,
            "edition_id": self.edition_id,
            "schema_version": self.schema_version,
            "config_digest": self.config_digest,
            "binning_digest": self.binning_digest,
            "circuit_state": self.circuit_state,
            "ood_rejected": self.ood_rejected,
            "fallback_level": self.fallback_level.value,
            "matched_cohort_key": self.matched_cohort_key,
            "fallback_fields": list(self.fallback_fields),
            "canonical_values": dict(self.canonical_values),
            "bin_indices": dict(self.bin_indices),
            "standardized_values": dict(self.standardized_values),
            "effective_renewal_confidence": self.effective_renewal_confidence,
            "history_summary": dict(self.history_summary),
            "provenance_notes": list(self.provenance_notes),
        }
