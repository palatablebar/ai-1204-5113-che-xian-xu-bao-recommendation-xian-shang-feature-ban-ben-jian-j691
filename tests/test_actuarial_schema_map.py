"""M2 actuarial_schema_map 单元测试：半开生效区间判重与 SQLite WAL 乐观锁升版。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import (
    ActuarialSchemaMapService,
    EffectiveWindowOverlapError,
    SchemaResolutionError,
    StaleEditionConflictError,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config


class TestActuarialSchemaMap(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "schema_test.db"
        self.store = FeatureWalStore(self.db_path)
        self.svc = ActuarialSchemaMapService(self.store)
        self.policy = load_policy_config()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bootstrap_idempotent_and_wal_mode(self) -> None:
        first = self.svc.bootstrap_from_policy(self.policy)
        second = self.svc.bootstrap_from_policy(self.policy)
        self.assertEqual(len(first), 2)
        self.assertEqual([e.edition_id for e in first], [e.edition_id for e in second])
        self.assertEqual(self.store.journal_mode(), "wal")

    def test_half_open_boundary_resolution_exact(self) -> None:
        self.svc.bootstrap_from_policy(self.policy)
        # 2025-12-31T23:59:59Z 落入 v1，而临界点 2026-01-01T00:00:00Z 严格落入 v2
        ed_before = self.svc.resolve_active_edition("auto_renewal_ranker", "2025-12-31T23:59:59Z")
        ed_boundary = self.svc.resolve_active_edition("auto_renewal_ranker", "2026-01-01T00:00:00Z")
        self.assertEqual(ed_before.edition_id, "ed_v1_2025")
        self.assertEqual(ed_boundary.edition_id, "ed_v2_2026")

    def test_overlapping_effective_window_rejected(self) -> None:
        """拒绝与已有生效区间存在交集的契约版本注册。"""
        self.svc.bootstrap_from_policy(self.policy)
        with self.assertRaises(EffectiveWindowOverlapError) as ctx:
            self.svc.register_edition(
                edition_id="ed_v2_overlap",
                contract_family="auto_renewal_ranker",
                schema_version="v2",
                effective_from="2026-06-01T00:00:00Z",
                effective_until="2027-06-01T00:00:00Z",
                field_aliases={"vehicle_age_years": {"target": "vehicle_age_years", "scale": 1.0}},
                binning_edges={"vehicle_age_years": [0.0, 5.0, 10.0]},
                standardized_features=["vehicle_age_years"],
            )
        self.assertIn("ed_v2_2026", ctx.exception.conflicts[0])

    def test_adjacent_non_overlapping_window_allowed(self) -> None:
        self.svc.bootstrap_from_policy(self.policy)
        snap = self.svc.register_edition(
            edition_id="ed_v3_2027",
            contract_family="auto_renewal_ranker",
            schema_version="v3",
            effective_from="2027-01-01T00:00:00Z",
            effective_until="2028-01-01T00:00:00Z",
            field_aliases={"vehicle_age_years": {"target": "vehicle_age_years", "scale": 1.0}},
            binning_edges={"vehicle_age_years": [0.0, 3.0, 8.0, 15.0]},
            standardized_features=["vehicle_age_years"],
        )
        self.assertEqual(snap.lock_version, 1)
        resolved = self.svc.resolve_active_edition("auto_renewal_ranker", "2027-01-01T00:00:00Z")
        self.assertEqual(resolved.edition_id, "ed_v3_2027")

    def test_optimistic_lock_rejects_stale_upgrade(self) -> None:
        """陈旧 lock_version 提交必须被 SQLite WAL 乐观锁拒绝，不能覆盖新配置。"""
        self.svc.bootstrap_from_policy(self.policy)
        before = self.svc.get_edition("ed_v2_2026")
        self.assertEqual(before.lock_version, 1)

        upgrade = self.svc.upgrade_edition(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"vehicle_age_years": [0.0, 2.0, 4.0, 8.0, 15.0]},
        )
        self.assertEqual(upgrade.new_lock_version, 2)
        self.assertNotEqual(upgrade.previous_digest, upgrade.new_digest)
        self.assertIn("vehicle_age_years", upgrade.changed_features)

        # 陈旧客户端仍携带 lock_version=1 尝试覆盖，必须触发 StaleEditionConflictError
        with self.assertRaises(StaleEditionConflictError) as ctx:
            self.svc.upgrade_edition(
                edition_id="ed_v2_2026",
                expected_lock_version=1,
                new_binning_edges={"vehicle_age_years": [0.0, 1.0, 10.0]},
            )
        self.assertEqual(ctx.exception.expected_lock, 1)
        self.assertEqual(ctx.exception.actual_lock, 2)
        after = self.svc.get_edition("ed_v2_2026")
        self.assertEqual(after.binning_edges["vehicle_age_years"], (0.0, 2.0, 4.0, 8.0, 15.0))

    def test_non_monotonic_binning_edges_rejected(self) -> None:
        self.svc.bootstrap_from_policy(self.policy)
        with self.assertRaises(ValueError):
            self.svc.upgrade_edition(
                edition_id="ed_v2_2026",
                expected_lock_version=1,
                new_binning_edges={"vehicle_age_years": [0.0, 5.0, 5.0, 10.0]},
            )

    def test_unresolved_timestamp_raises_lookup_error(self) -> None:
        self.svc.bootstrap_from_policy(self.policy)
        with self.assertRaises(SchemaResolutionError):
            self.svc.resolve_active_edition("auto_renewal_ranker", "2024-05-01T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
