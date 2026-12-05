"""M3 跨版本核保分箱桥接核心引擎：Welford 零方差稳定归约与防穿越 OOF 拟合。"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
    WelfordFeatureStats,
)
from insure_rec_features.core.feature_wal_db import canonical_sha256
from insure_rec_features.policy_wire_parser.contracts import (
    FieldPresenceState,
    WireFeatureRecord,
)


def _to_utc(ts_text: str) -> datetime:
    cleaned = ts_text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_welford_stats(
    feature_name: str,
    values: Sequence[float],
    eps: float = 1e-8,
) -> WelfordFeatureStats:
    """单趟 Welford 在线均值与方差归约，并将 eps 置于 sqrt(var + eps) 内部。"""
    finite_vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if eps <= 0.0:
        raise ValueError("welford eps 必须为正数")
    count = len(finite_vals)
    if count == 0:
        return WelfordFeatureStats(
            feature_name=feature_name,
            count=0,
            mean=0.0,
            variance=0.0,
            std_with_eps=math.sqrt(eps),
            eps=eps,
            is_constant=True,
        )

    mean = 0.0
    m2 = 0.0
    for idx, x in enumerate(finite_vals, 1):
        delta = x - mean
        mean += delta / idx
        delta2 = x - mean
        m2 += delta * delta2

    variance = max(0.0, m2 / count)
    is_constant = variance <= 1e-15
    std_safe = math.sqrt(variance + eps)
    return WelfordFeatureStats(
        feature_name=feature_name,
        count=count,
        mean=mean,
        variance=variance,
        std_with_eps=std_safe,
        eps=eps,
        is_constant=is_constant,
    )


def standardize_value_safe(value: float, stats: WelfordFeatureStats) -> float:
    """使用 Welford 统计量执行防除零、防灾难性抵消标准化。"""
    if not math.isfinite(value):
        raise ValueError(f"特征 {stats.feature_name} 出现非有限数值: {value}")
    if stats.is_constant:
        return 0.0
    return (value - stats.mean) / stats.std_with_eps


def assign_half_open_bin(value: float | None, edges: Sequence[float]) -> str:
    """按严格递增边界切分半开分箱，缺失值进入显式 MISSING 独立桶。"""
    if value is None or not math.isfinite(value):
        return "B_MISSING"
    if value < edges[0]:
        return "B_UNDERFLOW"
    for idx in range(len(edges) - 1):
        if edges[idx] <= value < edges[idx + 1]:
            return f"B_{idx:02d}"
    return f"B_{len(edges) - 1:02d}_TAIL"


def all_bin_labels(edges: Sequence[float]) -> list[str]:
    labels = ["B_UNDERFLOW"]
    for idx in range(len(edges) - 1):
        labels.append(f"B_{idx:02d}")
    labels.append(f"B_{len(edges) - 1:02d}_TAIL")
    labels.append("B_MISSING")
    return labels


def cohort_encoding_key(region_tier: str, vehicle_class: str) -> str:
    return f"{region_tier}|{vehicle_class}"


def fit_historical_artifact(
    edition: SchemaEditionSnapshot,
    historical_rows: Sequence[Mapping[str, Any]],
    train_cutoff_utc: str,
    oof_smoothing_prior: float = 10.0,
    welford_eps: float = 1e-8,
) -> BinningArtifact:
    """仅使用严格早于 train_cutoff_utc 的历史训练折拟合分箱参考分布、Welford 统计与 OOF 目标编码。"""
    cutoff_dt = _to_utc(train_cutoff_utc)
    eligible: list[Mapping[str, Any]] = []
    dropped_future = 0

    for row in historical_rows:
        ev_ts = str(row.get("event_ts", "")).strip()
        if not ev_ts:
            dropped_future += 1
            continue
        if _to_utc(ev_ts) < cutoff_dt:
            eligible.append(row)
        else:
            dropped_future += 1

    if not eligible:
        raise ValueError("历史训练窗内无有效样本（所有记录均晚于或等于 train_cutoff_utc）")

    # 1. Welford 统计量仅基于历史窗内样本计算
    welford_map: dict[str, WelfordFeatureStats] = {}
    for feat in edition.standardized_features:
        vals: list[float] = []
        for row in eligible:
            raw = row.get(feat)
            if raw is not None and isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                vals.append(float(raw))
        welford_map[feat] = compute_welford_stats(feat, vals, eps=welford_eps)

    # 2. 严格 Out-of-Fold (OOF) 续保率目标编码：每条训练样本只用其它折统计量
    total_labels = [1.0 if int(r.get("renewed_label", 0)) > 0 else 0.0 for r in eligible]
    global_prior = math.fsum(total_labels) / len(total_labels)

    oof_train: dict[str, float] = {}
    for idx, row in enumerate(eligible):
        pid = str(row.get("policy_id", f"row_{idx}"))
        my_fold = row.get("fold_id", idx)
        ckey = cohort_encoding_key(
            str(row.get("region_tier", "*")),
            str(row.get("vehicle_class", "*")),
        )
        other_rows = [
            (other, lbl)
            for other, lbl in zip(eligible, total_labels)
            if other.get("fold_id", -999999) != my_fold
        ]
        if not other_rows:
            oof_train[pid] = round(global_prior, 8)
            continue
        other_prior = math.fsum(lbl for _, lbl in other_rows) / len(other_rows)
        cat_sum = 0.0
        cat_cnt = 0
        for other, lbl in other_rows:
            okey = cohort_encoding_key(
                str(other.get("region_tier", "*")),
                str(other.get("vehicle_class", "*")),
            )
            if okey == ckey:
                cat_sum += lbl
                cat_cnt += 1
        encoded = (cat_sum + oof_smoothing_prior * other_prior) / (
            cat_cnt + oof_smoothing_prior
        )
        oof_train[pid] = round(encoded, 8)

    # 3. 冻结供线上推理使用的群体平滑编码（仅来自 eligible 历史窗）
    cohort_agg: dict[str, list[float]] = {}
    for row, lbl in zip(eligible, total_labels):
        ckey = cohort_encoding_key(
            str(row.get("region_tier", "*")),
            str(row.get("vehicle_class", "*")),
        )
        cohort_agg.setdefault(ckey, []).append(lbl)
    cohort_encodings: dict[str, float] = {}
    for ckey, lbls in sorted(cohort_agg.items()):
        smoothed = (math.fsum(lbls) + oof_smoothing_prior * global_prior) / (
            len(lbls) + oof_smoothing_prior
        )
        cohort_encodings[ckey] = round(smoothed, 8)

    # 4. 计算当前契约版本分箱切点下的参考分布（供 M4 PSI 漂移监测消费）
    ref_dists: dict[str, dict[str, float]] = {}
    n_eligible = len(eligible)
    for feat, edges in sorted(edition.binning_edges.items()):
        counts = {label: 0 for label in all_bin_labels(edges)}
        for row in eligible:
            raw = row.get(feat)
            val = float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else None
            b_label = assign_half_open_bin(val, edges)
            counts[b_label] = counts.get(b_label, 0) + 1
        ref_dists[feat] = {
            label: round(cnt / n_eligible, 8) for label, cnt in counts.items()
        }

    digest_payload = {
        "edition_id": edition.edition_id,
        "config_digest": edition.config_digest,
        "train_cutoff_utc": train_cutoff_utc,
        "fitted_row_count": n_eligible,
        "welford_eps": welford_eps,
        "oof_smoothing_prior": oof_smoothing_prior,
        "welford_means": {k: round(v.mean, 10) for k, v in sorted(welford_map.items())},
        "welford_vars": {k: round(v.variance, 10) for k, v in sorted(welford_map.items())},
        "cohort_encodings": cohort_encodings,
        "ref_dists": ref_dists,
    }
    binning_digest = canonical_sha256(digest_payload)

    return BinningArtifact(
        edition_id=edition.edition_id,
        schema_version=edition.schema_version,
        config_digest=edition.config_digest,
        train_cutoff_utc=train_cutoff_utc,
        fitted_row_count=n_eligible,
        dropped_future_count=dropped_future,
        global_renewal_prior=round(global_prior, 8),
        oof_smoothing_prior=oof_smoothing_prior,
        welford_stats=welford_map,
        cohort_target_encodings=cohort_encodings,
        oof_training_encodings=oof_train,
        reference_bin_distributions=ref_dists,
        binning_digest=binning_digest,
    )


def align_wire_record(
    record: WireFeatureRecord,
    edition: SchemaEditionSnapshot,
    artifact: BinningArtifact,
) -> AlignedFeatureFrame:
    """将 v1/v2 原始续保报文映射到当前生效契约的标准特征空间、分箱桶与 Welford 标准化值。"""
    if artifact.edition_id != edition.edition_id or artifact.config_digest != edition.config_digest:
        raise ValueError(
            "分箱制品与当前契约版本摘要不匹配："
            f"artifact=({artifact.edition_id},{artifact.config_digest[:12]}) vs "
            f"edition=({edition.edition_id},{edition.config_digest[:12]})"
        )

    canonical_values: dict[str, float | None] = {
        feat: None for feat in edition.standardized_features
    }
    notes: list[str] = []

    # 优先读取目标标准名，其次按契约别名表执行量纲缩放映射
    for src_field, raw_val in sorted(record.raw_fields.items()):
        state = record.presence_mask.get(src_field, FieldPresenceState.MISSING_SENTINEL)
        if state != FieldPresenceState.OBSERVED or raw_val is None:
            continue
        alias_rule = edition.field_aliases.get(src_field)
        if alias_rule is None:
            continue
        target = alias_rule.target_field
        if target not in canonical_values:
            continue
        # 若标准字段名本身已写入则不被旧别名覆盖
        if canonical_values[target] is not None and src_field != target:
            continue
        scaled = float(raw_val) * alias_rule.scale
        canonical_values[target] = round(scaled, 8)
        if src_field != target or abs(alias_rule.scale - 1.0) > 1e-12:
            notes.append(f"mapped:{src_field}->{target}(x{alias_rule.scale:.6g})")

    missing_fields = tuple(
        sorted(feat for feat, val in canonical_values.items() if val is None)
    )

    bin_indices: dict[str, str] = {}
    for feat, edges in sorted(edition.binning_edges.items()):
        bin_indices[feat] = assign_half_open_bin(canonical_values.get(feat), edges)

    standardized_values: dict[str, float | None] = {}
    for feat in edition.standardized_features:
        val = canonical_values.get(feat)
        if val is None:
            standardized_values[feat] = None
        else:
            stats = artifact.welford_stats[feat]
            standardized_values[feat] = round(standardize_value_safe(val, stats), 8)

    ckey = cohort_encoding_key(record.region_tier, record.vehicle_class)
    cohort_prior = artifact.cohort_target_encodings.get(ckey, artifact.global_renewal_prior)

    return AlignedFeatureFrame(
        policy_id=record.policy_id,
        wire_version=record.wire_version,
        edition_id=edition.edition_id,
        schema_version=edition.schema_version,
        config_digest=edition.config_digest,
        binning_digest=artifact.binning_digest,
        region_tier=record.region_tier,
        vehicle_class=record.vehicle_class,
        coverage_plan=record.coverage_plan,
        raw_logit=record.raw_logit,
        canonical_values=canonical_values,
        missing_fields=missing_fields,
        bin_indices=bin_indices,
        standardized_values=standardized_values,
        cohort_oof_prior=cohort_prior,
        history_summary=dict(record.history_summary),
        alignment_notes=tuple(sorted(set(notes))),
    )
