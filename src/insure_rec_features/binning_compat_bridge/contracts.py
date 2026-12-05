"""M3 跨版本分箱对齐与防穿越统计拟合公开契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WelfordFeatureStats:
    """单个数值特征的 Welford 单趟在线均值、方差与防除零标准差。"""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_with_eps: float
    eps: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_with_eps": self.std_with_eps,
            "eps": self.eps,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class BinningArtifact:
    """仅基于历史训练折拟合冻结的分箱与标准化制品（绑定契约版本摘要）。"""

    edition_id: str
    schema_version: str
    config_digest: str
    train_cutoff_utc: str
    fitted_row_count: int
    dropped_future_count: int
    global_renewal_prior: float
    oof_smoothing_prior: float
    welford_stats: dict[str, WelfordFeatureStats]
    cohort_target_encodings: dict[str, float]
    oof_training_encodings: dict[str, float]
    reference_bin_distributions: dict[str, dict[str, float]]
    binning_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "schema_version": self.schema_version,
            "config_digest": self.config_digest,
            "train_cutoff_utc": self.train_cutoff_utc,
            "fitted_row_count": self.fitted_row_count,
            "dropped_future_count": self.dropped_future_count,
            "global_renewal_prior": self.global_renewal_prior,
            "oof_smoothing_prior": self.oof_smoothing_prior,
            "welford_stats": {k: v.to_dict() for k, v in self.welford_stats.items()},
            "cohort_target_encodings": dict(self.cohort_target_encodings),
            "oof_training_encodings": dict(self.oof_training_encodings),
            "reference_bin_distributions": {
                k: dict(v) for k, v in self.reference_bin_distributions.items()
            },
            "binning_digest": self.binning_digest,
        }


@dataclass(frozen=True)
class AlignedFeatureFrame:
    """完成跨版本别名归一、分箱编码与 Welford 标准化的模型输入特征帧。"""

    policy_id: str
    wire_version: str
    edition_id: str
    schema_version: str
    config_digest: str
    binning_digest: str
    region_tier: str
    vehicle_class: str
    coverage_plan: str
    raw_logit: float | None
    canonical_values: dict[str, float | None]
    missing_fields: tuple[str, ...]
    bin_indices: dict[str, str]
    standardized_values: dict[str, float | None]
    cohort_oof_prior: float
    history_summary: dict[str, float]
    alignment_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "wire_version": self.wire_version,
            "edition_id": self.edition_id,
            "schema_version": self.schema_version,
            "config_digest": self.config_digest,
            "binning_digest": self.binning_digest,
            "region_tier": self.region_tier,
            "vehicle_class": self.vehicle_class,
            "coverage_plan": self.coverage_plan,
            "raw_logit": self.raw_logit,
            "canonical_values": dict(self.canonical_values),
            "missing_fields": list(self.missing_fields),
            "bin_indices": dict(self.bin_indices),
            "standardized_values": dict(self.standardized_values),
            "cohort_oof_prior": self.cohort_oof_prior,
            "history_summary": dict(self.history_summary),
            "alignment_notes": list(self.alignment_notes),
        }
