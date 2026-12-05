"""M3 binning_compat_bridge 单元测试：Welford 零方差稳定归约与防穿越 OOF 拟合。"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.policy_wire_parser import PolicyWireParserService


class TestBinningCompatBridge(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeatureWalStore(Path(self._tmp.name) / "binning_test.db")
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        self.parser = PolicyWireParserService()
        sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "renewal_realtime_normal.json"
        self.sample_data = json.loads(sample_path.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_welford_catastrophic_cancellation_and_zero_variance(self) -> None:
        """大偏移微小扰动（1e8 + eps）与全常数切片下 Welford 稳定且不除零。"""
        shifted = [1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0, 1e8 + 4.0]
        stats = self.bridge.welford_summary("insured_amount_cny", shifted, eps=1e-8)
        # 真实方差为 1.25，Welford 应精确贴近 1.25 且无负方差/NaN
        self.assertAlmostEqual(stats.variance, 1.25, places=6)
        self.assertFalse(stats.is_constant)
        self.assertTrue(math.isfinite(stats.std_with_eps))

        const_slice = [100000.0, 100000.0, 100000.0, 100000.0]
        const_stats = self.bridge.welford_summary("insured_amount_cny", const_slice, eps=1e-8)
        self.assertTrue(const_stats.is_constant)
        self.assertEqual(const_stats.variance, 0.0)
        self.assertAlmostEqual(const_stats.std_with_eps, 1e-4, places=9)

    def test_no_future_or_validation_leakage(self) -> None:
        """修改未来时间戳或验证集样本绝不改变历史拟合统计量与 OOF 编码。"""
        base_rows = copy.deepcopy(self.sample_data["historical_training_folds"])
        cutoff = self.sample_data["train_cutoff_utc"]

        future_a = [
            {
                "policy_id": "FUT-1",
                "event_ts": "2026-05-10T00:00:00Z",
                "fold_id": 9,
                "region_tier": "T1_METRO",
                "vehicle_class": "SUV_NEV",
                "vehicle_age_years": 99.0,
                "prior_claims_3y": 50.0,
                "annual_mileage_km": 999999.0,
                "ncd_factor": 5.0,
                "insured_amount_cny": 9999999.0,
                "renewed_label": 0,
            }
        ]
        future_b = [
            {
                "policy_id": "FUT-1",
                "event_ts": "2026-05-10T00:00:00Z",
                "fold_id": 9,
                "region_tier": "T1_METRO",
                "vehicle_class": "SUV_NEV",
                "vehicle_age_years": 0.1,
                "prior_claims_3y": 0.0,
                "annual_mileage_km": 100.0,
                "ncd_factor": 0.5,
                "insured_amount_cny": 50000.0,
                "renewed_label": 1,
            }
        ]

        art_base = self.bridge.fit_historical(self.edition, base_rows, cutoff)
        art_a = self.bridge.fit_historical(self.edition, base_rows + future_a, cutoff)
        art_b = self.bridge.fit_historical(self.edition, base_rows + future_b, cutoff)

        self.assertEqual(art_a.dropped_future_count, 1)
        self.assertEqual(art_base.binning_digest, art_a.binning_digest)
        self.assertEqual(art_a.binning_digest, art_b.binning_digest)
        self.assertEqual(art_base.oof_training_encodings, art_a.oof_training_encodings)

    def test_oof_encoding_excludes_own_fold_label(self) -> None:
        """ 细粒度校验：翻转 fold=0 样本标签绝不改变 fold=0 自身的 OOF 编码。"""
        rows_orig = copy.deepcopy(self.sample_data["historical_training_folds"])
        rows_flipped = copy.deepcopy(rows_orig)
        for row in rows_flipped:
            if row["fold_id"] == 0:
                row["renewed_label"] = 1 - int(row["renewed_label"])

        cutoff = self.sample_data["train_cutoff_utc"]
        art_orig = self.bridge.fit_historical(self.edition, rows_orig, cutoff)
        art_flip = self.bridge.fit_historical(self.edition, rows_flipped, cutoff)

        for row in rows_orig:
            if row["fold_id"] == 0:
                pid = row["policy_id"]
                self.assertEqual(
                    art_orig.oof_training_encodings[pid],
                    art_flip.oof_training_encodings[pid],
                )

    def test_cross_version_v1_v2_alignment_equivalence(self) -> None:
        artifact = self.bridge.fit_historical(
            self.edition,
            self.sample_data["historical_training_folds"],
            self.sample_data["train_cutoff_utc"],
        )
        v1_env = {
            "policy_id": "EQ-V1",
            "wire_version": "v1",
            "event_ts": "2026-06-15T08:00:00Z",
            "region_tier": "T1_METRO",
            "vehicle_class": "SUV_NEV",
            "coverage_plan": "FULL_COMPREHENSIVE",
            "payload": {
                "car_age_months": 36,
                "claim_cnt_36m": 1,
                "mileage_km": 15000,
                "ncd_coef": 0.80,
                "sum_insured": 250000,
            },
        }
        v2_env = {
            "policy_id": "EQ-V2",
            "wire_version": "v2",
            "event_ts": "2026-06-15T08:00:00Z",
            "region_tier": "T1_METRO",
            "vehicle_class": "SUV_NEV",
            "coverage_plan": "FULL_COMPREHENSIVE",
            "payload": {
                "vehicle": {"vehicle_age_years": 3.0, "annual_km_wan": 1.5},
                "risk": {"prior_claims_3y": 1, "ncd_factor": 0.80},
                "policy": {"insured_amount_cny": 250000},
            },
        }
        f1 = self.bridge.align_record(self.parser.parse_single(v1_env), self.edition, artifact)
        f2 = self.bridge.align_record(self.parser.parse_single(v2_env), self.edition, artifact)
        self.assertEqual(f1.canonical_values, f2.canonical_values)
        self.assertEqual(f1.bin_indices, f2.bin_indices)
        self.assertEqual(f1.standardized_values, f2.standardized_values)

    def test_mismatched_edition_digest_rejected(self) -> None:
        artifact = self.bridge.fit_historical(
            self.edition,
            self.sample_data["historical_training_folds"],
            self.sample_data["train_cutoff_utc"],
        )
        upgraded = self.schema_svc.upgrade_edition(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"vehicle_age_years": [0.0, 2.0, 5.0, 10.0, 15.0]},
        ).snapshot
        rec = self.parser.parse_single(self.sample_data["live_envelopes"][0])
        with self.assertRaises(ValueError):
            self.bridge.align_record(rec, upgraded, artifact)

    def test_missing_fields_mapped_to_explicit_missing_bin(self) -> None:
        artifact = self.bridge.fit_historical(
            self.edition,
            self.sample_data["historical_training_folds"],
            self.sample_data["train_cutoff_utc"],
        )
        rec = self.parser.parse_single(
            {
                "policy_id": "MISS-1",
                "wire_version": "v2",
                "event_ts": "2026-06-15T08:00:00Z",
                "payload": {"vehicle": {"vehicle_age_years": "N/A", "annual_km_wan": 1.2}},
            }
        )
        aligned = self.bridge.align_record(rec, self.edition, artifact)
        self.assertIn("vehicle_age_years", aligned.missing_fields)
        self.assertEqual(aligned.bin_indices["vehicle_age_years"], "B_MISSING")
        self.assertIsNone(aligned.standardized_values["vehicle_age_years"])

    def test_all_future_rows_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bridge.fit_historical(
                self.edition,
                [{"policy_id": "F1", "event_ts": "2026-09-01T00:00:00Z"}],
                "2026-04-01T00:00:00Z",
            )


if __name__ == "__main__":
    unittest.main()
