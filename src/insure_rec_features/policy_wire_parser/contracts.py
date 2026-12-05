"""M1 实时续保报文解析公开数据契约与状态码定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FieldPresenceState(str, Enum):
    """单个原始特征字段的三态及以上观测语义。"""

    OBSERVED = "OBSERVED"
    MISSING_SENTINEL = "MISSING_SENTINEL"
    TIMEOUT_DROPPED = "TIMEOUT_DROPPED"
    MALFORMED_VALUE = "MALFORMED_VALUE"


class MetricBucketStatus(str, Enum):
    """线上/离线续保推荐排序桶指标计算状态码。"""

    OK = "OK"
    EMPTY_INPUT = "EMPTY_INPUT"
    EMPTY_POSITIVE_BUCKET = "EMPTY_POSITIVE_BUCKET"
    DEGENERATE_ALL_POSITIVE = "DEGENERATE_ALL_POSITIVE"


@dataclass(frozen=True)
class WireFeatureRecord:
    """解析后的单条续保特征报文记录（与是否拼批无关）。"""

    policy_id: str
    wire_version: str
    event_ts: str
    region_tier: str
    vehicle_class: str
    coverage_plan: str
    raw_logit: float | None
    raw_fields: dict[str, float | None]
    presence_mask: dict[str, FieldPresenceState]
    timeout_fields: tuple[str, ...]
    history_seq: tuple[float, ...]
    history_valid_len: int
    history_summary: dict[str, float]
    parse_warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "wire_version": self.wire_version,
            "event_ts": self.event_ts,
            "region_tier": self.region_tier,
            "vehicle_class": self.vehicle_class,
            "coverage_plan": self.coverage_plan,
            "raw_logit": self.raw_logit,
            "raw_fields": dict(self.raw_fields),
            "presence_mask": {k: v.value for k, v in self.presence_mask.items()},
            "timeout_fields": list(self.timeout_fields),
            "history_seq": list(self.history_seq),
            "history_valid_len": self.history_valid_len,
            "history_summary": dict(self.history_summary),
            "parse_warnings": list(self.parse_warnings),
        }


@dataclass(frozen=True)
class BatchParseResult:
    """拼批解析结果，包含动态 Padding 矩阵与精确有效长度掩码。"""

    records: tuple[WireFeatureRecord, ...]
    padded_history_matrix: tuple[tuple[float, ...], ...]
    valid_length_mask: tuple[tuple[int, ...], ...]
    max_seq_len: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.records),
            "max_seq_len": self.max_seq_len,
            "records": [r.to_dict() for r in self.records],
            "padded_history_matrix": [list(row) for row in self.padded_history_matrix],
            "valid_length_mask": [list(row) for row in self.valid_length_mask],
        }


@dataclass(frozen=True)
class RankingMetricReport:
    """续保推荐排序桶指标报告，显式处理全负样本与空桶语义。"""

    bucket_id: str
    status: MetricBucketStatus
    sample_count: int
    positive_count: int
    positive_rate: float | None
    pr_auc: float | None
    ndcg_at_k: float | None
    hit_rate_at_k: float | None
    f1_at_threshold: float | None
    naive_accuracy: float | None
    diagnostic_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_id": self.bucket_id,
            "status": self.status.value,
            "sample_count": self.sample_count,
            "positive_count": self.positive_count,
            "positive_rate": self.positive_rate,
            "pr_auc": self.pr_auc,
            "ndcg_at_k": self.ndcg_at_k,
            "hit_rate_at_k": self.hit_rate_at_k,
            "f1_at_threshold": self.f1_at_threshold,
            "naive_accuracy": self.naive_accuracy,
            "diagnostic_note": self.diagnostic_note,
        }
