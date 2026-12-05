"""M5 cohort_fallback_bank 单元测试：四级静态群体基线回退、OOD 置信度收紧与契约重投影。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.cohort_fallback_bank import (
    CohortBaselineProfile,
    CohortFallbackBankService,
    FallbackLevel,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.drift_circuit_watch import DriftCircuitWatchService
from insure_rec_features.policy_wire_parser import PolicyWireParserService


class TestCohortFallbackBank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeatureWalStore(Path(self._tmp.name) / "fallback_test.db")
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        self.parser = PolicyWireParserService()
        self.drift_svc = DriftCircuitWatchService.from_policy(self.policy)
        self.fallback_svc = CohortFallbackBankService.from_policy(self.policy)

        root = Path(__file__).resolve().parents[1]
        self.normal_data = json.loads(
            (root / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )
        self.degraded_data = json.loads(
            (root / "sample_data" / "renewal_degraded_anomalies.json").read_text(encoding="utf-8")
        )
        self.artifact = self.bridge.fit_historical(
            self.edition,
            self.normal_data["historical_training_folds"],
            self.normal_data["train_cutoff_utc"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_four_level_cohort_hierarchy_lookup(self) -> None:
        lvl1, p1 = self.fallback_svc.lookup_cohort("T1_METRO", "SUV_NEV", "FULL_COMPREHENSIVE")
        self.assertEqual(lvl1, FallbackLevel.L1_EXACT_COHORT)
        self.assertEqual(p1.renewal_prior, 0.74)

        lvl2, p2 = self.fallback_svc.lookup_cohort("T1_METRO", "SUV_NEV", "UNSEEN_PLAN")
        self.assertEqual(lvl2, FallbackLevel.L2_REGION_VEHICLE)
        self.assertEqual(p2.coverage_plan, "*")

        lvl3, p3 = self.fallback_svc.lookup_cohort("T3_COUNTY", "MPV_COMMERCIAL", "BASIC")
        self.assertEqual(lvl3, FallbackLevel.L3_VEHICLE_CLASS)
        self.assertEqual(p3.vehicle_class, "MPV_COMMERCIAL")

        lvl4, p4 = self.fallback_svc.lookup_cohort("T9_REMOTE", "TRUCK_HEAVY", "CUSTOM")
        self.assertEqual(lvl4, FallbackLevel.L4_GLOBAL_PRIOR)
        self.assertEqual(p4.cohort_key, "*|*|*")

    def test_healthy_frame_stays_l0_none(self) -> None:
        env = self.normal_data["live_envelopes"][0]
        aligned = self.bridge.align_record(
            self.parser.parse_single(env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        mat = self.fallback_svc.apply_fallback(aligned, verdict, self.edition, self.artifact)
        self.assertEqual(mat.fallback_level, FallbackLevel.L0_NONE)
        self.assertEqual(mat.fallback_fields, ())
        self.assertFalse(mat.ood_rejected)

    def test_missing_and_timeout_fields_filled_from_l1_cohort(self) -> None:
        env = self.degraded_data["live_envelopes"][0]
        aligned = self.bridge.align_record(
            self.parser.parse_single(env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        mat = self.fallback_svc.apply_fallback(aligned, verdict, self.edition, self.artifact)
        self.assertEqual(mat.fallback_level, FallbackLevel.L1_EXACT_COHORT)
        self.assertIn("annual_mileage_km", mat.fallback_fields)
        self.assertIn("vehicle_age_years", mat.fallback_fields)
        # 补全后的特征帧无空值、无 B_MISSING 且全部标准化值有限
        for feat in self.edition.standardized_features:
            self.assertTrue(math.isfinite(mat.canonical_values[feat]))
            self.assertTrue(math.isfinite(mat.standardized_values[feat]))
        for b_val in mat.bin_indices.values():
            self.assertNotEqual(b_val, "B_MISSING")

    def test_ood_frame_replaces_extremes_and_clamps_confidence(self) -> None:
        env = self.degraded_data["live_envelopes"][1]  # T2_PROVINCIAL, SEDAN_ICE, CUSTOM_RIDER_X -> L2
        aligned = self.bridge.align_record(
            self.parser.parse_single(env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.5)
        mat = self.fallback_svc.apply_fallback(aligned, verdict, self.edition, self.artifact)
        self.assertTrue(mat.ood_rejected)
        self.assertEqual(mat.fallback_level, FallbackLevel.L2_REGION_VEHICLE)
        # 极端 OOD 的 880,000 km 已被替换为群体基线 14,200 km，高自信 0.9999 被回退至群体先验 0.64
        self.assertAlmostEqual(mat.canonical_values["annual_mileage_km"], 14200.0, places=4)
        self.assertAlmostEqual(mat.effective_renewal_confidence, 0.64, places=4)

    def test_unknown_vehicle_class_falls_back_to_l4_global_prior(self) -> None:
        env = self.degraded_data["live_envelopes"][2]  # TRUCK_LIGHT 不在细分层中 -> L4
        aligned = self.bridge.align_record(
            self.parser.parse_single(env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        mat = self.fallback_svc.apply_fallback(aligned, verdict, self.edition, self.artifact)
        self.assertEqual(mat.fallback_level, FallbackLevel.L4_GLOBAL_PRIOR)
        self.assertEqual(mat.matched_cohort_key, "*|*|*")

    def test_missing_global_baseline_profile_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CohortFallbackBankService(
                [
                    CohortBaselineProfile(
                        region_tier="T1_METRO",
                        vehicle_class="SUV_NEV",
                        coverage_plan="*",
                        values={"vehicle_age_years": 2.0},
                        renewal_prior=0.7,
                    )
                ]
            )

    def test_edition_digest_mismatch_rejected(self) -> None:
        env = self.normal_data["live_envelopes"][0]
        aligned = self.bridge.align_record(
            self.parser.parse_single(env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        upgraded = self.schema_svc.upgrade_edition(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"vehicle_age_years": [0.0, 2.0, 6.0, 15.0]},
        ).snapshot
        with self.assertRaises(ValueError):
            self.fallback_svc.apply_fallback(aligned, verdict, upgraded, self.artifact)


if __name__ == "__main__":
    unittest.main()
