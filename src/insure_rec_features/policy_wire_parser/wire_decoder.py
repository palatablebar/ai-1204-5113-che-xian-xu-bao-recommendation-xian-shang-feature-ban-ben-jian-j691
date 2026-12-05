"""M1 实时续保报文解码引擎：v1/v2 展平、哨兵掩码、拼批不变性及空正样本安全排序指标。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from insure_rec_features.policy_wire_parser.contracts import (
    BatchParseResult,
    FieldPresenceState,
    MetricBucketStatus,
    RankingMetricReport,
    WireFeatureRecord,
)

MISSING_SENTINELS: frozenset[str] = frozenset(
    {"", "-", "--", "n/a", "na", "null", "none", "nan", "未知", "缺失", "空", "nil"}
)

DEFAULT_TIMEOUT_ALIAS_TO_RAW: dict[str, tuple[str, ...]] = {
    "vehicle_age_years": ("vehicle_age_years", "car_age_months"),
    "prior_claims_3y": ("prior_claims_3y", "claim_cnt_36m"),
    "annual_mileage_km": ("annual_mileage_km", "mileage_km", "annual_km_wan"),
    "ncd_factor": ("ncd_factor", "ncd_coef"),
    "insured_amount_cny": ("insured_amount_cny", "sum_insured"),
}


def _parse_numeric_cell(value: Any) -> tuple[float | None, FieldPresenceState]:
    """将单个原始报文单元格解析为有限浮点数与存在状态。"""
    if value is None:
        return None, FieldPresenceState.MISSING_SENTINEL
    if isinstance(value, bool):
        return None, FieldPresenceState.MALFORMED_VALUE
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return None, FieldPresenceState.MALFORMED_VALUE
        return num, FieldPresenceState.OBSERVED
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned.lower() in MISSING_SENTINELS or cleaned in MISSING_SENTINELS:
            return None, FieldPresenceState.MISSING_SENTINEL
        try:
            num = float(cleaned)
        except ValueError:
            return None, FieldPresenceState.MALFORMED_VALUE
        if not math.isfinite(num):
            return None, FieldPresenceState.MALFORMED_VALUE
        return num, FieldPresenceState.OBSERVED
    return None, FieldPresenceState.MALFORMED_VALUE


def flatten_wire_payload(payload: Mapping[str, Any], wire_version: str) -> dict[str, Any]:
    """展平 v1 平铺报文或 v2 嵌套核保报文，保留原始字段键名。"""
    flat: dict[str, Any] = {}
    if not isinstance(payload, Mapping):
        return flat
    if wire_version == "v2":
        for key, val in payload.items():
            if isinstance(val, Mapping):
                for sub_key, sub_val in val.items():
                    flat[str(sub_key)] = sub_val
            else:
                flat[str(key)] = val
    else:
        for key, val in payload.items():
            if isinstance(val, Mapping):
                for sub_key, sub_val in val.items():
                    flat[str(sub_key)] = sub_val
            else:
                flat[str(key)] = val
    return flat


def summarize_masked_history(
    padded_row: Sequence[float],
    valid_mask: Sequence[int],
) -> dict[str, float]:
    """严格按有效长度掩码计算单条序列统计量，彻底隔离动态 Padding 零值。"""
    valid_values: list[float] = []
    for val, mask_flag in zip(padded_row, valid_mask):
        if mask_flag == 1 and math.isfinite(val):
            valid_values.append(float(val))

    valid_len = len(valid_values)
    if valid_len == 0:
        return {
            "hist_valid_count": 0.0,
            "hist_mean": 0.0,
            "hist_max": 0.0,
            "hist_last": 0.0,
            "hist_trend_delta": 0.0,
            "hist_l2_rms": 0.0,
        }

    total = math.fsum(valid_values)
    mean_val = total / valid_len
    max_val = max(valid_values)
    last_val = valid_values[-1]
    trend_delta = valid_values[-1] - valid_values[0] if valid_len >= 2 else 0.0
    sq_sum = math.fsum(v * v for v in valid_values)
    l2_rms = math.sqrt(sq_sum / valid_len)
    return {
        "hist_valid_count": float(valid_len),
        "hist_mean": round(mean_val, 8),
        "hist_max": round(max_val, 8),
        "hist_last": round(last_val, 8),
        "hist_trend_delta": round(trend_delta, 8),
        "hist_l2_rms": round(l2_rms, 8),
    }


def decode_single_envelope(
    envelope: Mapping[str, Any],
    pad_to_len: int | None = None,
) -> tuple[WireFeatureRecord, tuple[float, ...], tuple[int, ...]]:
    """解码单条实时续保特征报文，并按需构造不污染统计量的 Padding 行与掩码。"""
    policy_id = str(envelope.get("policy_id", "")).strip()
    if not policy_id:
        raise ValueError("报文缺少必填字段 policy_id")

    wire_version = str(envelope.get("wire_version", "v2")).strip().lower()
    event_ts = str(envelope.get("event_ts", "")).strip()
    region_tier = str(envelope.get("region_tier", "*")).strip() or "*"
    vehicle_class = str(envelope.get("vehicle_class", "*")).strip() or "*"
    coverage_plan = str(envelope.get("coverage_plan", "*")).strip() or "*"

    raw_logit_val, logit_state = _parse_numeric_cell(envelope.get("raw_logit"))
    raw_logit = raw_logit_val if logit_state == FieldPresenceState.OBSERVED else None

    timeout_raw = envelope.get("timeout_fields") or []
    timeout_fields = tuple(str(x).strip() for x in timeout_raw if str(x).strip())
    timeout_expanded: set[str] = set(timeout_fields)
    for canonical_name in timeout_fields:
        for alias in DEFAULT_TIMEOUT_ALIAS_TO_RAW.get(canonical_name, ()):
            timeout_expanded.add(alias)

    payload = envelope.get("payload") or {}
    flat_payload = flatten_wire_payload(payload, wire_version)

    raw_fields: dict[str, float | None] = {}
    presence_mask: dict[str, FieldPresenceState] = {}
    warnings: list[str] = []

    for key, raw_val in sorted(flat_payload.items()):
        if key in timeout_expanded:
            raw_fields[key] = None
            presence_mask[key] = FieldPresenceState.TIMEOUT_DROPPED
            warnings.append(f"field_timeout:{key}")
            continue
        parsed, state = _parse_numeric_cell(raw_val)
        raw_fields[key] = parsed
        presence_mask[key] = state
        if state == FieldPresenceState.MALFORMED_VALUE:
            warnings.append(f"malformed_numeric:{key}")
        elif state == FieldPresenceState.MISSING_SENTINEL:
            warnings.append(f"missing_sentinel:{key}")

    for tf in timeout_fields:
        if tf not in raw_fields:
            raw_fields[tf] = None
            presence_mask[tf] = FieldPresenceState.TIMEOUT_DROPPED

    raw_hist = envelope.get("history_events") or []
    clean_hist: list[float] = []
    for item in raw_hist:
        num, st = _parse_numeric_cell(item)
        if st == FieldPresenceState.OBSERVED and num is not None:
            clean_hist.append(num)
        else:
            warnings.append("dropped_invalid_history_point")

    valid_len = len(clean_hist)
    target_len = max(valid_len, pad_to_len or valid_len)
    padded_row = tuple(clean_hist + [0.0] * (target_len - valid_len))
    valid_mask = tuple([1] * valid_len + [0] * (target_len - valid_len))

    # 关键不变量：仅使用 valid_mask == 1 的位置汇总单样本序列特征，屏蔽所有 Padding
    hist_summary = summarize_masked_history(padded_row, valid_mask)

    record = WireFeatureRecord(
        policy_id=policy_id,
        wire_version=wire_version,
        event_ts=event_ts,
        region_tier=region_tier,
        vehicle_class=vehicle_class,
        coverage_plan=coverage_plan,
        raw_logit=raw_logit,
        raw_fields=raw_fields,
        presence_mask=presence_mask,
        timeout_fields=timeout_fields,
        history_seq=tuple(clean_hist),
        history_valid_len=valid_len,
        history_summary=hist_summary,
        parse_warnings=tuple(sorted(set(warnings))),
    )
    return record, padded_row, valid_mask


def decode_batch_envelopes(envelopes: Sequence[Mapping[str, Any]]) -> BatchParseResult:
    """批量解码变长历史序列报文，统一动态补零对齐同时保持逐样本统计量绝对不变。"""
    if not envelopes:
        return BatchParseResult(
            records=(),
            padded_history_matrix=(),
            valid_length_mask=(),
            max_seq_len=0,
        )

    max_len = 0
    for env in envelopes:
        seq = env.get("history_events") or []
        valid_cnt = 0
        for item in seq:
            _, st = _parse_numeric_cell(item)
            if st == FieldPresenceState.OBSERVED:
                valid_cnt += 1
        if valid_cnt > max_len:
            max_len = valid_cnt

    records: list[WireFeatureRecord] = []
    padded_rows: list[tuple[float, ...]] = []
    masks: list[tuple[int, ...]] = []
    for env in envelopes:
        rec, prow, mask = decode_single_envelope(env, pad_to_len=max_len)
        records.append(rec)
        padded_rows.append(prow)
        masks.append(mask)

    return BatchParseResult(
        records=tuple(records),
        padded_history_matrix=tuple(padded_rows),
        valid_length_mask=tuple(masks),
        max_seq_len=max_len,
    )


def compute_safe_ranking_metrics(
    bucket_id: str,
    scores: Sequence[float],
    labels: Sequence[int],
    k: int = 5,
    threshold: float = 0.5,
) -> RankingMetricReport:
    """计算续保推荐排序桶指标，显式阻断全负样本/空集导致的 0/0 崩溃与准确率虚高。"""
    if len(scores) != len(labels):
        raise ValueError("scores 与 labels 长度必须一致")
    n = len(scores)
    if n == 0:
        return RankingMetricReport(
            bucket_id=bucket_id,
            status=MetricBucketStatus.EMPTY_INPUT,
            sample_count=0,
            positive_count=0,
            positive_rate=None,
            pr_auc=None,
            ndcg_at_k=None,
            hit_rate_at_k=None,
            f1_at_threshold=None,
            naive_accuracy=None,
            diagnostic_note="空样本桶，跳过指标聚合避免除零",
        )

    binary_labels = [1 if int(lbl) > 0 else 0 for lbl in labels]
    pos_count = sum(binary_labels)
    pos_rate = pos_count / n

    preds = [1 if float(sc) >= threshold else 0 for sc in scores]
    tp = sum(1 for p, y in zip(preds, binary_labels) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(preds, binary_labels) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(preds, binary_labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, binary_labels) if p == 0 and y == 1)
    naive_acc = (tp + tn) / n

    if pos_count == 0:
        return RankingMetricReport(
            bucket_id=bucket_id,
            status=MetricBucketStatus.EMPTY_POSITIVE_BUCKET,
            sample_count=n,
            positive_count=0,
            positive_rate=0.0,
            pr_auc=None,
            ndcg_at_k=None,
            hit_rate_at_k=None,
            f1_at_threshold=0.0,
            naive_accuracy=round(naive_acc, 6),
            diagnostic_note=(
                f"桶内无正样本（n={n}, naive_acc={naive_acc:.4f}），"
                "排序类指标置空以防 0/0 崩溃并警示全负预测准确率失真"
            ),
        )

    # 按预测分降序排列，分数相同按原始索引稳定排序
    order = sorted(range(n), key=lambda idx: (-float(scores[idx]), idx))
    sorted_labels = [binary_labels[i] for i in order]

    # PR-AUC (Average Precision 精确阶梯积分)
    cum_tp = 0
    ap_sum = 0.0
    for rank_idx, lbl in enumerate(sorted_labels, 1):
        if lbl == 1:
            cum_tp += 1
            ap_sum += cum_tp / rank_idx
    pr_auc = ap_sum / pos_count

    # NDCG@K 与 HitRate@K
    top_k = max(1, min(k, n))
    dcg = 0.0
    for rank_idx, lbl in enumerate(sorted_labels[:top_k], 1):
        if lbl == 1:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(pos_count, top_k)
    idcg = sum(1.0 / math.log2(rank_idx + 1) for rank_idx in range(1, ideal_hits + 1))
    ndcg_k = dcg / idcg if idcg > 0.0 else 0.0
    hit_rate_k = 1.0 if any(sorted_labels[:top_k]) else 0.0

    denom_f1 = 2 * tp + fp + fn
    f1_val = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0

    status = (
        MetricBucketStatus.DEGENERATE_ALL_POSITIVE
        if pos_count == n
        else MetricBucketStatus.OK
    )
    note = (
        "桶内全部为正样本，PR-AUC 恒为 1.0，需结合负样本覆盖率解读"
        if status == MetricBucketStatus.DEGENERATE_ALL_POSITIVE
        else "正常排序桶评估完成"
    )
    return RankingMetricReport(
        bucket_id=bucket_id,
        status=status,
        sample_count=n,
        positive_count=pos_count,
        positive_rate=round(pos_rate, 6),
        pr_auc=round(pr_auc, 6),
        ndcg_at_k=round(ndcg_k, 6),
        hit_rate_at_k=round(hit_rate_k, 6),
        f1_at_threshold=round(f1_val, 6),
        naive_accuracy=round(naive_acc, 6),
        diagnostic_note=note,
    )
