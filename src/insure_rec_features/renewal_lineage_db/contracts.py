"""M7 续保特征帧血缘台账与审计报告公开数据契约。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RenewalLineageRecord:
    """单次特征帧物化的全链路血缘记录。"""

    lineage_id: str
    policy_id: str
    wire_version: str
    edition_id: str
    schema_version: str
    config_digest: str
    binning_digest: str
    cache_disposition: str
    circuit_state: str
    ood_rejected: bool
    fallback_level: str
    fallback_fields: tuple[str, ...]
    frame_digest: str
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lineage_id": self.lineage_id,
            "policy_id": self.policy_id,
            "wire_version": self.wire_version,
            "edition_id": self.edition_id,
            "schema_version": self.schema_version,
            "config_digest": self.config_digest,
            "binning_digest": self.binning_digest,
            "cache_disposition": self.cache_disposition,
            "circuit_state": self.circuit_state,
            "ood_rejected": self.ood_rejected,
            "fallback_level": self.fallback_level,
            "fallback_fields": list(self.fallback_fields),
            "frame_digest": self.frame_digest,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class EditionAuditEvent:
    """契约版本升版、缓存清退或熔断切换审计事件。"""

    event_id: str
    event_type: str
    edition_id: str
    detail: dict[str, Any]
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "edition_id": self.edition_id,
            "detail": dict(self.detail),
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class LineageAuditReport:
    """血缘台账汇总对账报告，支持确定性摘要与原子 JSON 导出。"""

    total_records: int
    ood_rejected_count: int
    degraded_fallback_count: int
    cache_disposition_counts: dict[str, int]
    fallback_level_counts: dict[str, int]
    edition_counts: dict[str, int]
    wire_version_counts: dict[str, int]
    audit_event_count: int
    report_digest: str
    recent_records: tuple[RenewalLineageRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "ood_rejected_count": self.ood_rejected_count,
            "degraded_fallback_count": self.degraded_fallback_count,
            "cache_disposition_counts": dict(self.cache_disposition_counts),
            "fallback_level_counts": dict(self.fallback_level_counts),
            "edition_counts": dict(self.edition_counts),
            "wire_version_counts": dict(self.wire_version_counts),
            "audit_event_count": self.audit_event_count,
            "report_digest": self.report_digest,
            "recent_records": [r.to_dict() for r in self.recent_records],
        }
