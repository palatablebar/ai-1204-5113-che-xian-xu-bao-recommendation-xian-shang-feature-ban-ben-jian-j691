"""M3 跨版本核保分箱桥接公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.binning_aligner import (
    align_wire_record,
    assign_half_open_bin,
    compute_welford_stats,
    fit_historical_artifact,
    standardize_value_safe,
)
from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
    WelfordFeatureStats,
)
from insure_rec_features.policy_wire_parser.contracts import WireFeatureRecord


class BinningCompatBridgeService:
    """协调历史训练折防穿越拟合、跨版本分箱对齐与 Welford 稳定标准化。"""

    def fit_historical(
        self,
        edition: SchemaEditionSnapshot,
        historical_rows: Sequence[Mapping[str, Any]],
        train_cutoff_utc: str,
        oof_smoothing_prior: float = 10.0,
        welford_eps: float = 1e-8,
    ) -> BinningArtifact:
        return fit_historical_artifact(
            edition=edition,
            historical_rows=historical_rows,
            train_cutoff_utc=train_cutoff_utc,
            oof_smoothing_prior=oof_smoothing_prior,
            welford_eps=welford_eps,
        )

    def align_record(
        self,
        record: WireFeatureRecord,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
    ) -> AlignedFeatureFrame:
        return align_wire_record(record, edition, artifact)

    def align_batch(
        self,
        records: Sequence[WireFeatureRecord],
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
    ) -> list[AlignedFeatureFrame]:
        return [align_wire_record(rec, edition, artifact) for rec in records]

    def reproject_canonical_values(
        self,
        canonical_values: Mapping[str, float],
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
    ) -> tuple[dict[str, str], dict[str, float]]:
        """供兜底补全后将静态群体均值重新投影至当前生效契约的分箱与标准化空间。"""
        bins: dict[str, str] = {}
        for feat, edges in sorted(edition.binning_edges.items()):
            bins[feat] = assign_half_open_bin(canonical_values.get(feat), edges)
        std_vals: dict[str, float] = {}
        for feat in edition.standardized_features:
            val = float(canonical_values[feat])
            std_vals[feat] = round(standardize_value_safe(val, artifact.welford_stats[feat]), 8)
        return bins, std_vals

    def welford_summary(
        self,
        feature_name: str,
        values: Sequence[float],
        eps: float = 1e-8,
    ) -> WelfordFeatureStats:
        return compute_welford_stats(feature_name, values, eps=eps)
