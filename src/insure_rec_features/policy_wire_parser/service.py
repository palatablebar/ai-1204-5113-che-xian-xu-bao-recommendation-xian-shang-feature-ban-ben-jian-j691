"""M1 实时续保特征报文解析公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.policy_wire_parser.contracts import (
    BatchParseResult,
    RankingMetricReport,
    WireFeatureRecord,
)
from insure_rec_features.policy_wire_parser.wire_decoder import (
    compute_safe_ranking_metrics,
    decode_batch_envelopes,
    decode_single_envelope,
)


class PolicyWireParserService:
    """封装实时续保报文解析、拼批不变性核验与安全排序指标评估。"""

    def parse_single(self, envelope: Mapping[str, Any]) -> WireFeatureRecord:
        record, _, _ = decode_single_envelope(envelope)
        return record

    def parse_batch(self, envelopes: Sequence[Mapping[str, Any]]) -> BatchParseResult:
        return decode_batch_envelopes(envelopes)

    def verify_batch_invariance(
        self,
        envelopes: Sequence[Mapping[str, Any]],
        atol: float = 1e-6,
    ) -> dict[str, Any]:
        """逐条对比 batch=1 单独解码与混长短拼批解码的最大数值误差。"""
        batch_result = decode_batch_envelopes(envelopes)
        max_abs_diff = 0.0
        mismatches: list[str] = []

        for env, batched_rec in zip(envelopes, batch_result.records):
            single_rec = self.parse_single(env)
            if single_rec.raw_fields != batched_rec.raw_fields:
                mismatches.append(f"{single_rec.policy_id}:raw_fields")
            for stat_key, single_val in single_rec.history_summary.items():
                batched_val = batched_rec.history_summary.get(stat_key, 0.0)
                diff = abs(single_val - batched_val)
                if diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > atol:
                    mismatches.append(f"{single_rec.policy_id}:{stat_key}:{diff:.2e}")

        return {
            "invariant": len(mismatches) == 0 and max_abs_diff <= atol,
            "sample_count": len(envelopes),
            "max_seq_len": batch_result.max_seq_len,
            "max_abs_diff": max_abs_diff,
            "mismatches": mismatches,
        }

    def evaluate_ranking_bucket(
        self,
        bucket_id: str,
        scores: Sequence[float],
        labels: Sequence[int],
        k: int = 5,
        threshold: float = 0.5,
    ) -> RankingMetricReport:
        return compute_safe_ranking_metrics(
            bucket_id=bucket_id,
            scores=scores,
            labels=labels,
            k=k,
            threshold=threshold,
        )
