"""端到端集成测试：CLI、ThreadingHTTPServer、跨模块 WAL 状态传播、脏数据降级与反朴素反例。"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from insure_rec_features.actuarial_schema_map import StaleEditionConflictError
from insure_rec_features.cli import (
    RenewalFeatureOrchestrator,
    main as cli_main,
    run_degraded_scenario,
    run_demo_scenario,
)
from insure_rec_features.server import create_server


class TestEndToEndIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e_wal.db"
        self.root = Path(__file__).resolve().parents[1]
        self.normal_file = self.root / "sample_data" / "renewal_realtime_normal.json"
        self.degraded_file = self.root / "sample_data" / "renewal_degraded_anomalies.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_and_degraded_emit_valid_json(self) -> None:
        demo_out = run_demo_scenario()
        self.assertEqual(demo_out["mode"], "demo")
        self.assertTrue(demo_out["first_pass"]["batch_invariance"]["invariant"])
        self.assertEqual(
            demo_out["second_pass_dispositions"],
            ["HIT", "HIT", "HIT", "HIT"],
        )

        deg_out = run_degraded_scenario()
        self.assertEqual(deg_out["mode"], "degraded")
        self.assertEqual(
            deg_out["empty_positive_ranking_report"]["status"],
            "EMPTY_POSITIVE_BUCKET",
        )
        self.assertTrue(deg_out["zero_variance_welford_check"]["is_constant"])
        self.assertGreater(deg_out["materialization"]["lineage_summary"]["ood_rejected_count"], 0)

    def test_cli_materialize_and_upgrade_subcommands(self) -> None:
        report_path = Path(self._tmp.name) / "cli_audit.json"
        buf = io.StringIO()
        import contextlib

        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "materialize",
                    "--input",
                    str(self.normal_file),
                    "--db",
                    str(self.db_path),
                    "--report-out",
                    str(report_path),
                ]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed["materialized_frames"]), 4)
        self.assertTrue(report_path.is_file())

        buf_up = io.StringIO()
        with contextlib.redirect_stdout(buf_up):
            rc_up = cli_main(
                [
                    "upgrade-schema",
                    "--db",
                    str(self.db_path),
                    "--edition-id",
                    "ed_v2_2026",
                    "--expected-lock",
                    "1",
                    "--feature",
                    "vehicle_age_years",
                    "--edges",
                    "0,2,5,9,15",
                ]
            )
        self.assertEqual(rc_up, 0)
        up_json = json.loads(buf_up.getvalue())
        self.assertEqual(up_json["upgrade"]["new_lock_version"], 2)
        self.assertEqual(up_json["evicted_cache_entries"], 4)

    def test_wal_schema_upgrade_propagates_across_five_modules(self) -> None:
        """跨模块状态传播：M2 WAL 升版 -> M3 重算分箱摘要 -> M6 失效旧缓存 -> M5 重投影 -> M7 血缘记录。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        envelopes = json.loads(self.normal_file.read_text(encoding="utf-8"))["live_envelopes"]

        pass1 = orch.materialize_envelopes(envelopes)
        old_digest = pass1["edition"]["config_digest"]
        old_bin_digest = pass1["binning_digest"]

        # 第二次相同配置必须全部 HIT
        pass2 = orch.materialize_envelopes(envelopes)
        self.assertTrue(
            all(item["cache_disposition"] == "HIT" for item in pass2["materialized_frames"])
        )

        # M2 乐观锁升版 -> 自动传播到 M3/M6/M7
        up = orch.upgrade_schema_and_propagate(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"annual_mileage_km": [0.0, 10000.0, 16000.0, 30000.0, 60000.0]},
        )
        self.assertNotEqual(up["upgrade"]["new_digest"], old_digest)
        self.assertNotEqual(up["new_binning_digest"], old_bin_digest)
        self.assertEqual(up["evicted_cache_entries"], 4)

        # 升版后再次物化不得命中旧缓存（因已批量清退，重新 MISS_BUILT 且绑定新摘要）
        pass3 = orch.materialize_envelopes(envelopes)
        self.assertEqual(pass3["edition"]["config_digest"], up["upgrade"]["new_digest"])
        for item in pass3["materialized_frames"]:
            self.assertEqual(item["cache_disposition"], "MISS_BUILT")
            self.assertEqual(item["frame"]["config_digest"], up["upgrade"]["new_digest"])
            self.assertEqual(item["frame"]["binning_digest"], up["new_binning_digest"])

        # 陈旧 lock_version=1 再次提交必须被拒绝
        with self.assertRaises(StaleEditionConflictError):
            orch.upgrade_schema_and_propagate(
                edition_id="ed_v2_2026",
                expected_lock_version=1,
                new_binning_edges={"annual_mileage_km": [0.0, 5000.0, 50000.0]},
            )

    def test_http_server_ephemeral_port_routes_and_conflict_status(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urlopen(f"{base}/healthz", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["journal_mode"], "wal")

            with urlopen(f"{base}/routes", timeout=5) as resp:
                routes = json.loads(resp.read().decode("utf-8"))["routes"]
                paths = {r["path"] for r in routes}
                self.assertIn("/api/features/materialize", paths)
                self.assertIn("/api/schema/upgrade", paths)

            envelopes = json.loads(self.normal_file.read_text(encoding="utf-8"))["live_envelopes"]
            req = Request(
                f"{base}/api/features/materialize",
                data=json.dumps({"envelopes": envelopes}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                mat = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(mat["materialized_frames"]), 4)

            # 首次乐观锁升版返回 200
            up_body = json.dumps(
                {
                    "edition_id": "ed_v2_2026",
                    "expected_lock_version": 1,
                    "new_binning_edges": {"vehicle_age_years": [0.0, 2.0, 6.0, 12.0]},
                }
            ).encode("utf-8")
            with urlopen(
                Request(
                    f"{base}/api/schema/upgrade",
                    data=up_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ),
                timeout=5,
            ) as resp:
                self.assertEqual(resp.status, 200)

            # 陈旧 lock_version=1 再次提交必须返回 HTTP 409 Conflict
            with self.assertRaises(HTTPError) as err:
                urlopen(
                    Request(
                        f"{base}/api/schema/upgrade",
                        data=up_body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    ),
                    timeout=5,
                )
            self.assertEqual(err.exception.code, 409)

            with urlopen(f"{base}/api/lineage/report", timeout=5) as resp:
                rep = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rep["summary"]["total_records"], 4)
                self.assertEqual(len(rep["audit_events"]), 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_anti_naive_degraded_pipeline_has_zero_nan_or_missing_bins(self) -> None:
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        degraded = json.loads(self.degraded_file.read_text(encoding="utf-8"))["live_envelopes"]
        out = orch.materialize_envelopes(degraded)

        self.assertEqual(len(out["materialized_frames"]), 4)
        for item in out["materialized_frames"]:
            frame = item["frame"]
            self.assertNotEqual(frame["fallback_level"], "L0_NONE")
            for b_label in frame["bin_indices"].values():
                self.assertNotEqual(b_label, "B_MISSING")
            for z_val in frame["standardized_values"].values():
                self.assertIsInstance(z_val, float)
                self.assertGreaterEqual(z_val, -100.0)
                self.assertLessEqual(z_val, 100.0)

    def test_http_module_endpoints_wire_metrics_and_fallback_resolve(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            req_m = Request(
                f"{base}/api/wire/metrics",
                data=json.dumps(
                    {"bucket_id": "zero_pos", "scores": [0.8, 0.2], "labels": [0, 0]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_m, timeout=5) as resp:
                m_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(m_res["status"], "EMPTY_POSITIVE_BUCKET")

            req_f = Request(
                f"{base}/api/fallback/resolve",
                data=json.dumps(
                    {
                        "region_tier": "T1_METRO",
                        "vehicle_class": "SUV_NEV",
                        "coverage_plan": "FULL_COMPREHENSIVE",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_f, timeout=5) as resp:
                f_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(f_res["fallback_level"], "L1_EXACT_COHORT")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_wal_cross_process_fresh_orchestrator_sees_upgraded_edition(self) -> None:
        orch1 = RenewalFeatureOrchestrator(db_path=self.db_path)
        up = orch1.upgrade_schema_and_propagate(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"prior_claims_3y": [0.0, 1.0, 2.0, 4.0, 8.0]},
        )
        orch2 = RenewalFeatureOrchestrator(db_path=self.db_path)
        ed = orch2.schema_map.get_edition("ed_v2_2026")
        self.assertEqual(ed.lock_version, 2)
        self.assertEqual(ed.config_digest, up["upgrade"]["new_digest"])

    def test_v1_and_v2_equivalent_envelopes_produce_identical_feature_vectors(self) -> None:
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        envelopes = [
            {
                "policy_id": "PARITY-V1",
                "wire_version": "v1",
                "event_ts": "2026-06-15T08:00:00Z",
                "region_tier": "T1_METRO",
                "vehicle_class": "SUV_NEV",
                "coverage_plan": "FULL_COMPREHENSIVE",
                "raw_logit": 1.1,
                "payload": {
                    "car_age_months": 24,
                    "claim_cnt_36m": 0,
                    "mileage_km": 15000,
                    "ncd_coef": 0.78,
                    "sum_insured": 265000,
                },
                "history_events": [14.0, 15.0],
            },
            {
                "policy_id": "PARITY-V2",
                "wire_version": "v2",
                "event_ts": "2026-06-15T08:00:00Z",
                "region_tier": "T1_METRO",
                "vehicle_class": "SUV_NEV",
                "coverage_plan": "FULL_COMPREHENSIVE",
                "raw_logit": 1.1,
                "payload": {
                    "vehicle": {"vehicle_age_years": 2.0, "annual_km_wan": 1.5},
                    "risk": {"prior_claims_3y": 0, "ncd_factor": 0.78},
                    "policy": {"insured_amount_cny": 265000},
                },
                "history_events": [14.0, 15.0],
            },
        ]
        res = orch.materialize_envelopes(envelopes)
        f1 = res["materialized_frames"][0]["frame"]
        f2 = res["materialized_frames"][1]["frame"]
        self.assertEqual(f1["canonical_values"], f2["canonical_values"])
        self.assertEqual(f1["bin_indices"], f2["bin_indices"])
        self.assertEqual(f1["standardized_values"], f2["standardized_values"])
        self.assertEqual(f1["effective_renewal_confidence"], f2["effective_renewal_confidence"])


if __name__ == "__main__":
    unittest.main()
