"""M1 policy_wire_parser 单元测试：报文展平、哨兵三态、拼批不变性与空正样本安全指标。"""

from __future__ import annotations

import unittest

from insure_rec_features.policy_wire_parser import (
    FieldPresenceState,
    MetricBucketStatus,
    PolicyWireParserService,
)


class TestPolicyWireParser(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PolicyWireParserService()

    def test_parse_v1_flat_envelope(self) -> None:
        env = {
            "policy_id": "POL-V1-01",
            "wire_version": "v1",
            "event_ts": "2026-06-15T08:00:00Z",
            "region_tier": "T1_METRO",
            "vehicle_class": "SUV_NEV",
            "coverage_plan": "FULL_COMPREHENSIVE",
            "raw_logit": 1.25,
            "payload": {
                "car_age_months": 36,
                "claim_cnt_36m": 1,
                "mileage_km": "15,200",
                "ncd_coef": 0.78,
                "sum_insured": 260000,
            },
            "history_events": [12.0, 15.2],
        }
        rec = self.svc.parse_single(env)
        self.assertEqual(rec.policy_id, "POL-V1-01")
        self.assertEqual(rec.raw_fields["mileage_km"], 15200.0)
        self.assertEqual(rec.presence_mask["car_age_months"], FieldPresenceState.OBSERVED)
        self.assertEqual(rec.history_valid_len, 2)
        self.assertAlmostEqual(rec.history_summary["hist_mean"], 13.6, places=6)

    def test_parse_v2_nested_envelope_and_sentinels(self) -> None:
        env = {
            "policy_id": "POL-V2-02",
            "wire_version": "v2",
            "event_ts": "2026-06-15T08:05:00Z",
            "timeout_fields": ["annual_mileage_km"],
            "payload": {
                "vehicle": {"vehicle_age_years": "N/A", "annual_km_wan": 1.5},
                "risk": {"prior_claims_3y": "-", "ncd_factor": "未知"},
                "policy": {"insured_amount_cny": "bad_num"},
            },
            "history_events": [],
        }
        rec = self.svc.parse_single(env)
        self.assertEqual(rec.presence_mask["vehicle_age_years"], FieldPresenceState.MISSING_SENTINEL)
        self.assertEqual(rec.presence_mask["prior_claims_3y"], FieldPresenceState.MISSING_SENTINEL)
        self.assertEqual(rec.presence_mask["ncd_factor"], FieldPresenceState.MISSING_SENTINEL)
        self.assertEqual(rec.presence_mask["annual_km_wan"], FieldPresenceState.TIMEOUT_DROPPED)
        self.assertEqual(rec.presence_mask["insured_amount_cny"], FieldPresenceState.MALFORMED_VALUE)
        self.assertIsNone(rec.raw_fields["annual_km_wan"])
        self.assertEqual(rec.history_summary["hist_valid_count"], 0.0)

    def test_batch_invariance_under_heterogeneous_padding(self) -> None:
        """短序列与长序列混排动态 Padding 拼批，单条统计量与 batch=1 严格一致。"""
        envelopes = [
            {
                "policy_id": "SHORT-1",
                "wire_version": "v1",
                "event_ts": "2026-06-15T08:01:00Z",
                "payload": {"car_age_months": 24, "mileage_km": 10000},
                "history_events": [10.0],
            },
            {
                "policy_id": "LONG-8",
                "wire_version": "v2",
                "event_ts": "2026-06-15T08:02:00Z",
                "payload": {"vehicle": {"vehicle_age_years": 5.0, "annual_km_wan": 2.1}},
                "history_events": [11.0, 14.0, 18.0, 22.0, 19.0, 25.0, 21.0, 24.0],
            },
            {
                "policy_id": "EMPTY-0",
                "wire_version": "v2",
                "event_ts": "2026-06-15T08:03:00Z",
                "payload": {"vehicle": {"vehicle_age_years": 3.0}},
                "history_events": [],
            },
        ]
        batch = self.svc.parse_batch(envelopes)
        self.assertEqual(batch.max_seq_len, 8)
        self.assertEqual(batch.valid_length_mask[0], (1, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(batch.valid_length_mask[2], (0, 0, 0, 0, 0, 0, 0, 0))

        # 朴素实现若对 padded_history_matrix[0] 直接取均值会算成 10.0/8 = 1.25，本项目必须精确为 10.0
        self.assertAlmostEqual(batch.records[0].history_summary["hist_mean"], 10.0, places=7)
        check = self.svc.verify_batch_invariance(envelopes, atol=1e-6)
        self.assertTrue(check["invariant"])
        self.assertLessEqual(check["max_abs_diff"], 1e-6)

    def test_empty_positive_bucket_safe_metrics(self) -> None:
        """全负样本桶不得抛出 0/0 异常，且显式返回 EMPTY_POSITIVE_BUCKET 状态码。"""
        report = self.svc.evaluate_ranking_bucket(
            bucket_id="zero_pos_fleet",
            scores=[0.12, 0.08, 0.05, 0.02, 0.01],
            labels=[0, 0, 0, 0, 0],
            k=3,
            threshold=0.5,
        )
        self.assertEqual(report.status, MetricBucketStatus.EMPTY_POSITIVE_BUCKET)
        self.assertIsNone(report.pr_auc)
        self.assertIsNone(report.ndcg_at_k)
        self.assertIsNone(report.hit_rate_at_k)
        self.assertEqual(report.f1_at_threshold, 0.0)
        # 显式暴露朴素全猜负类的 1.0 虚高准确率供对账警示
        self.assertEqual(report.naive_accuracy, 1.0)

    def test_empty_input_bucket_safe_status(self) -> None:
        report = self.svc.evaluate_ranking_bucket("empty_bucket", [], [])
        self.assertEqual(report.status, MetricBucketStatus.EMPTY_INPUT)
        self.assertEqual(report.sample_count, 0)
        self.assertIsNone(report.pr_auc)

    def test_normal_ranking_bucket_pr_auc_and_ndcg(self) -> None:
        report = self.svc.evaluate_ranking_bucket(
            bucket_id="normal_renewal_q2",
            scores=[0.95, 0.85, 0.60, 0.40, 0.10],
            labels=[1, 0, 1, 0, 0],
            k=3,
            threshold=0.5,
        )
        self.assertEqual(report.status, MetricBucketStatus.OK)
        self.assertEqual(report.positive_count, 2)
        # 排序后正样本在第 1 和第 3 位：AP = (1/1 + 2/3) / 2 = 5/6
        self.assertAlmostEqual(report.pr_auc or 0.0, 5.0 / 6.0, places=5)
        self.assertGreater(report.ndcg_at_k or 0.0, 0.8)
        self.assertEqual(report.hit_rate_at_k, 1.0)

    def test_missing_policy_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.parse_single({"wire_version": "v1", "payload": {}})

    def test_non_finite_numeric_rejected_as_malformed(self) -> None:
        env = {
            "policy_id": "POL-INF",
            "wire_version": "v1",
            "payload": {"mileage_km": float("inf"), "ncd_coef": float("nan")},
        }
        rec = self.svc.parse_single(env)
        self.assertEqual(rec.presence_mask["mileage_km"], FieldPresenceState.MALFORMED_VALUE)
        self.assertEqual(rec.presence_mask["ncd_coef"], FieldPresenceState.MALFORMED_VALUE)
        self.assertIsNone(rec.raw_fields["mileage_km"])


if __name__ == "__main__":
    unittest.main()
