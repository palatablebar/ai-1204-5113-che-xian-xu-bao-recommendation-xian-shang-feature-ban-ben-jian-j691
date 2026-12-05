"""M7 renewal_lineage_db 单元测试：血缘台账落库、升版审计、过滤查询与原子 JSON 报告。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.renewal_lineage_db import RenewalLineageDbService
from insure_rec_features.underwrite_feat_cache import (
    CacheDisposition,
    CacheLookupResult,
)


class TestRenewalLineageDb(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "lineage_test.db"
        self.store = FeatureWalStore(self.db_path)
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.lineage_svc = RenewalLineageDbService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_cache_result(
        self,
        policy_id: str,
        wire_version: str = "v2",
        disposition: CacheDisposition = CacheDisposition.MISS_BUILT,
        ood_rejected: bool = False,
        fallback_level: str = "L0_NONE",
        fallback_fields: list[str] | None = None,
        edition_id: str = "ed_v2_2026",
    ) -> CacheLookupResult:
        return CacheLookupResult(
            cache_key=f"ck_{policy_id}_{disposition.value}",
            policy_id=policy_id,
            edition_id=edition_id,
            config_digest="cfg_digest_a",
            binning_digest="bin_digest_a",
            disposition=disposition,
            invalidated_previous_keys=(),
            frame_payload={
                "policy_id": policy_id,
                "wire_version": wire_version,
                "schema_version": "v2",
                "circuit_state": "OPEN_FALLBACK" if ood_rejected else "CLOSED",
                "ood_rejected": ood_rejected,
                "fallback_level": fallback_level,
                "fallback_fields": fallback_fields or [],
                "canonical_values": {"vehicle_age_years": 3.0},
            },
        )

    def test_append_and_query_by_policy_and_edition(self) -> None:
        rec1 = self.lineage_svc.record_materialization(
            self._make_cache_result("P-100", wire_version="v1")
        )
        self.lineage_svc.record_materialization(
            self._make_cache_result("P-200", wire_version="v2", edition_id="ed_v1_2025")
        )
        self.assertTrue(rec1.lineage_id.startswith("lin_"))
        by_policy = self.lineage_svc.query_records(policy_id="P-100")
        self.assertEqual(len(by_policy), 1)
        self.assertEqual(by_policy[0].wire_version, "v1")

        by_edition = self.lineage_svc.query_records(edition_id="ed_v1_2025")
        self.assertEqual(len(by_edition), 1)
        self.assertEqual(by_edition[0].policy_id, "P-200")

    def test_audit_summary_conservation_counts(self) -> None:
        self.lineage_svc.record_materialization(
            self._make_cache_result("P-1", disposition=CacheDisposition.MISS_BUILT)
        )
        self.lineage_svc.record_materialization(
            self._make_cache_result("P-1", disposition=CacheDisposition.HIT)
        )
        self.lineage_svc.record_materialization(
            self._make_cache_result(
                "P-2",
                disposition=CacheDisposition.INVALIDATED_REBUILT,
                ood_rejected=True,
                fallback_level="L2_REGION_VEHICLE",
                fallback_fields=["annual_mileage_km"],
            )
        )
        report = self.lineage_svc.summarize_audit()
        self.assertEqual(report.total_records, 3)
        self.assertEqual(report.ood_rejected_count, 1)
        self.assertEqual(report.degraded_fallback_count, 1)
        self.assertEqual(sum(report.cache_disposition_counts.values()), report.total_records)
        self.assertEqual(sum(report.fallback_level_counts.values()), report.total_records)

    def test_record_edition_upgrade_audit_event(self) -> None:
        upgrade = self.schema_svc.upgrade_edition(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"prior_claims_3y": [0.0, 1.0, 3.0, 6.0]},
        )
        evt = self.lineage_svc.record_edition_upgrade(upgrade, evicted_cache_entries=7)
        self.assertEqual(evt.event_type, "EDITION_UPGRADED")
        self.assertEqual(evt.detail["evicted_cache_entries"], 7)
        events = self.lineage_svc.list_audit_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].edition_id, "ed_v2_2026")

    def test_atomic_json_report_export_and_reload(self) -> None:
        self.lineage_svc.record_materialization(
            self._make_cache_result(
                "P-EXP-1",
                fallback_level="L1_EXACT_COHORT",
                fallback_fields=["ncd_factor"],
            )
        )
        out_file = Path(self._tmp.name) / "nested" / "lineage_report.json"
        written, report = self.lineage_svc.write_atomic_audit_report(out_file)
        self.assertTrue(written.is_file())
        parsed = json.loads(written.read_text(encoding="utf-8"))
        self.assertEqual(parsed["report"]["report_digest"], report.report_digest)
        self.assertEqual(parsed["report"]["total_records"], 1)
        # 原子替换后目录中不得残留 .tmp 临时文件
        tmp_leftovers = list(written.parent.glob("*.tmp"))
        self.assertEqual(tmp_leftovers, [])

    def test_report_digest_deterministic_for_identical_state(self) -> None:
        self.lineage_svc.record_materialization(self._make_cache_result("P-DET-1"))
        r1 = self.lineage_svc.summarize_audit()
        r2 = self.lineage_svc.summarize_audit()
        self.assertEqual(r1.report_digest, r2.report_digest)

    def test_empty_ledger_summary_safe(self) -> None:
        report = self.lineage_svc.summarize_audit()
        self.assertEqual(report.total_records, 0)
        self.assertEqual(report.ood_rejected_count, 0)
        self.assertEqual(report.recent_records, ())

    def test_fallback_fields_roundtrip_preserved(self) -> None:
        fields = ["annual_mileage_km", "ncd_factor", "vehicle_age_years"]
        self.lineage_svc.record_materialization(
            self._make_cache_result(
                "P-FB-1",
                fallback_level="L4_GLOBAL_PRIOR",
                fallback_fields=fields,
            )
        )
        rows = self.lineage_svc.query_records(policy_id="P-FB-1")
        self.assertEqual(list(rows[0].fallback_fields), fields)


if __name__ == "__main__":
    unittest.main()
