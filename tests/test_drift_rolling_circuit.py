"""M4 持久化滚动窗漂移熔断测试：小批噪声免疫、状态落盘恢复、探测窗验稳与置信收缩血缘。"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.cli import RenewalFeatureOrchestrator
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.drift_circuit_watch import (
    CircuitEvaluationMode,
    CircuitState,
    DriftCircuitWatchService,
)
from insure_rec_features.policy_wire_parser import PolicyWireParserService
from insure_rec_features.renewal_lineage_db.service import RenewalLineageDbService


def _mild_shift_envelopes(n: int, prefix: str) -> list[dict]:
    """构造单条完全正常、群体分布却系统性偏移的"静默畸变"报文。

    车龄全部落入 B_03、出险全部落入 B_02、里程全部落入 B_03（参考分布中
    各占 1/3、1/4、1/4），单样本 |z| 远小于 OOD 阈值，唯有分布层面可识别。
    """
    return [
        {
            "policy_id": f"{prefix}-{i}",
            "wire_version": "v2",
            "event_ts": "2026-06-15T10:00:00Z",
            "region_tier": "T1_METRO",
            "vehicle_class": "SUV_NEV",
            "coverage_plan": "FULL_COMPREHENSIVE",
            "raw_logit": 2.0,
            "payload": {
                "vehicle": {"vehicle_age_years": 8.0, "annual_km_wan": 3.0},
                "risk": {"prior_claims_3y": 2.5, "ncd_factor": 1.0},
                "policy": {"insured_amount_cny": 180000.0},
            },
        }
        for i in range(n)
    ]


class TestPersistentRollingCircuit(unittest.TestCase):
    """熔断器服务级测试：滚动窗、状态机与 WAL 持久化。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "rolling_circuit.db"
        self.store = FeatureWalStore(self.db_path)
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        self.parser = PolicyWireParserService()
        self.drift_svc = DriftCircuitWatchService.from_policy(self.policy, store=self.store)
        self.lineage_db = RenewalLineageDbService(self.store)

        root = Path(__file__).resolve().parents[1]
        self.normal_data = json.loads(
            (root / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )
        self.artifact = self.bridge.fit_historical(
            self.edition,
            self.normal_data["historical_training_folds"],
            self.normal_data["train_cutoff_utc"],
        )
        self.circuit_key = f"{self.edition.edition_id}:{self.edition.config_digest[:16]}"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _normal_envelopes(self, n: int, prefix: str, logit: float | None = None) -> list[dict]:
        base = self.normal_data["live_envelopes"]
        out = []
        for i in range(n):
            env = copy.deepcopy(base[i % len(base)])
            env["policy_id"] = f"{prefix}-{i}"
            if logit is not None:
                env["raw_logit"] = logit
            out.append(env)
        return out

    def _align(self, envelopes: list[dict]):
        parsed = self.parser.parse_batch(envelopes)
        return self.bridge.align_batch(parsed.records, self.edition, self.artifact)

    def _eval(self, envelopes: list[dict]):
        return self.drift_svc.inspect_batch_persistent(
            self._align(envelopes),
            self.artifact,
            circuit_key=self.circuit_key,
            temperature=1.2,
        )

    def test_tiny_noisy_batch_spared_by_insufficient_evidence(self) -> None:
        """寥寥几单的分箱偏移不再直接熔断：证据不足时维持原熔断态。"""
        frames = self._align(_mild_shift_envelopes(3, "TINY"))
        # 对照：旧的单批评估对同样三单直接误熔断
        pure = self.drift_svc.inspect_batch(frames, self.artifact, temperature=1.2)
        self.assertEqual(pure.overall_state, CircuitState.OPEN_FALLBACK)
        self.assertGreaterEqual(pure.max_psi, 0.25)

        res = self.drift_svc.inspect_batch_persistent(
            frames, self.artifact, circuit_key=self.circuit_key, temperature=1.2
        )
        self.assertEqual(res.evaluation_mode, CircuitEvaluationMode.INSUFFICIENT_EVIDENCE)
        self.assertEqual(res.circuit.state, CircuitState.CLOSED)
        self.assertEqual(res.circuit.tripped_features, ())
        self.assertEqual(res.batch_report.tripped_features, ())
        self.assertEqual(res.batch_report.overall_state, CircuitState.CLOSED)
        self.assertIsNone(res.transition)
        # 单条样本本身不是 OOD（|z| 与 L2 距离均在界限内）
        for verdict in res.batch_report.frame_verdicts.values():
            self.assertFalse(verdict.ood_rejected)

    def test_persistent_small_batch_drift_trips_via_rolling_window(self) -> None:
        """持续多批小样本静默畸变在滚动窗中累积证据，最终越线熔断。"""
        last = None
        for batch in range(6):
            last = self._eval(_mild_shift_envelopes(3, f"ROLL{batch}"))
        assert last is not None
        self.assertEqual(last.evaluation_mode, CircuitEvaluationMode.ROLLING_WINDOW)
        self.assertGreaterEqual(last.effective_sample_count, 16)
        self.assertEqual(last.circuit.state, CircuitState.OPEN_FALLBACK)
        self.assertTrue(len(last.circuit.tripped_features) >= 1)
        self.assertEqual(last.batch_report.overall_state, CircuitState.OPEN_FALLBACK)
        self.assertIsNotNone(last.transition)
        self.assertEqual(last.transition.from_state, CircuitState.CLOSED)  # type: ignore[union-attr]
        self.assertEqual(last.transition.to_state, CircuitState.OPEN_FALLBACK)  # type: ignore[union-attr]

    def test_circuit_state_survives_process_restart(self) -> None:
        """熔断态落盘：模拟进程重启后新服务实例精确恢复 OPEN 态与熔断特征集。"""
        tripped = self._eval(_mild_shift_envelopes(8, "TRIP"))
        self.assertEqual(tripped.evaluation_mode, CircuitEvaluationMode.SINGLE_BATCH)
        self.assertEqual(tripped.circuit.state, CircuitState.OPEN_FALLBACK)

        # 全新服务实例 + 全新存储连接，模拟失败重启
        svc2 = DriftCircuitWatchService.from_policy(
            self.policy, store=FeatureWalStore(self.db_path)
        )
        snap = svc2.circuit_snapshot(self.circuit_key)
        self.assertEqual(snap.state, CircuitState.OPEN_FALLBACK)
        self.assertEqual(snap.tripped_features, tripped.circuit.tripped_features)
        self.assertEqual(snap.state_version, tripped.circuit.state_version)

        # 重启后小批正常流量不足以洗脱：证据不足时原熔断态原样生效
        res = svc2.inspect_batch_persistent(
            self._align(self._normal_envelopes(3, "REBOOT")),
            self.artifact,
            circuit_key=self.circuit_key,
            temperature=1.2,
        )
        self.assertEqual(res.circuit.state, CircuitState.OPEN_FALLBACK)
        self.assertEqual(res.batch_report.overall_state, CircuitState.OPEN_FALLBACK)
        for verdict in res.batch_report.frame_verdicts.values():
            self.assertEqual(verdict.circuit_state, CircuitState.OPEN_FALLBACK)

    def test_probe_window_required_before_returning_to_closed(self) -> None:
        """熔断开启后须经连续探测窗口验稳方可退回常态，不得单次即恢复。"""
        self._eval(_mild_shift_envelopes(8, "TRIP"))

        probe1 = self._eval(self._normal_envelopes(8, "P1"))
        self.assertEqual(probe1.circuit.state, CircuitState.HALF_OPEN_DEGRADED)
        self.assertEqual(probe1.circuit.probe_stable_count, 1)
        self.assertIsNotNone(probe1.transition)
        self.assertEqual(probe1.transition.to_state, CircuitState.HALF_OPEN_DEGRADED)  # type: ignore[union-attr]

        probe2 = self._eval(self._normal_envelopes(8, "P2"))
        self.assertEqual(probe2.circuit.state, CircuitState.CLOSED)
        self.assertEqual(probe2.circuit.probe_stable_count, 0)
        self.assertEqual(probe2.circuit.tripped_features, ())
        self.assertEqual(probe2.transition.from_state, CircuitState.HALF_OPEN_DEGRADED)  # type: ignore[union-attr]
        self.assertEqual(probe2.transition.to_state, CircuitState.CLOSED)  # type: ignore[union-attr]

    def test_probe_relapse_reopens_circuit_and_resets_streak(self) -> None:
        """探测窗内再次出现漂移立即回退开启态并清零连续稳定计数。"""
        self._eval(_mild_shift_envelopes(8, "TRIP"))
        probe = self._eval(self._normal_envelopes(8, "P1"))
        self.assertEqual(probe.circuit.state, CircuitState.HALF_OPEN_DEGRADED)

        relapse = self._eval(_mild_shift_envelopes(8, "RELAPSE"))
        self.assertEqual(relapse.circuit.state, CircuitState.OPEN_FALLBACK)
        self.assertEqual(relapse.circuit.probe_stable_count, 0)
        self.assertIsNotNone(relapse.transition)
        self.assertEqual(relapse.transition.from_state, CircuitState.HALF_OPEN_DEGRADED)  # type: ignore[union-attr]
        self.assertEqual(relapse.transition.to_state, CircuitState.OPEN_FALLBACK)  # type: ignore[union-attr]
        self.assertIn("probe_relapsed", relapse.transition.reason)  # type: ignore[union-attr]

    def test_circuit_transitions_persisted_as_lineage_audit_events(self) -> None:
        """每次熔断状态迁移都作为血缘审计事件落盘，可供 M7 台账对账。"""
        self._eval(_mild_shift_envelopes(8, "TRIP"))
        self._eval(self._normal_envelopes(8, "P1"))
        self._eval(self._normal_envelopes(8, "P2"))

        events = [
            e for e in self.lineage_db.list_audit_events()
            if e.event_type == "CIRCUIT_STATE_TRANSITION"
        ]
        self.assertEqual(len(events), 3)
        paths = [(e.detail["from_state"], e.detail["to_state"]) for e in events]
        self.assertIn(("CLOSED", "OPEN_FALLBACK"), paths)
        self.assertIn(("OPEN_FALLBACK", "HALF_OPEN_DEGRADED"), paths)
        self.assertIn(("HALF_OPEN_DEGRADED", "CLOSED"), paths)
        for e in events:
            self.assertEqual(e.edition_id, self.edition.edition_id)
            self.assertEqual(e.detail["circuit_key"], self.circuit_key)
            self.assertIn("max_psi", e.detail)
            self.assertIn("evaluation_mode", e.detail)

    def test_empty_batch_keeps_current_state(self) -> None:
        res = self.drift_svc.inspect_batch_persistent(
            [], self.artifact, circuit_key=self.circuit_key, temperature=1.0
        )
        self.assertEqual(res.evaluation_mode, CircuitEvaluationMode.INSUFFICIENT_EVIDENCE)
        self.assertEqual(res.circuit.state, CircuitState.CLOSED)
        self.assertEqual(res.batch_report.overall_state, CircuitState.CLOSED)
        self.assertEqual(res.batch_report.max_psi, 0.0)


class TestMaterializeEntryCircuitIntegration(unittest.TestCase):
    """经现物化入口（orchestrator.materialize_envelopes）验明最终输出。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "materialize_circuit.db"
        self.orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        root = Path(__file__).resolve().parents[1]
        self.normal_data = json.loads(
            (root / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _normal_envelopes(self, n: int, prefix: str, logit: float | None = None) -> list[dict]:
        base = self.normal_data["live_envelopes"]
        out = []
        for i in range(n):
            env = copy.deepcopy(base[i % len(base)])
            env["policy_id"] = f"{prefix}-{i}"
            if logit is not None:
                env["raw_logit"] = logit
            out.append(env)
        return out

    def _in_distribution_envelopes(self, n: int, prefix: str, offset: int = 0) -> list[dict]:
        """按历史训练折取值构造分布内流量（分箱比例与参考分布一致）。"""
        rows = self.normal_data["historical_training_folds"]
        out = []
        for i in range(n):
            r = rows[(offset + i) % len(rows)]
            out.append(
                {
                    "policy_id": f"{prefix}-{i}",
                    "wire_version": "v2",
                    "event_ts": "2026-06-15T10:00:00Z",
                    "region_tier": r["region_tier"],
                    "vehicle_class": r["vehicle_class"],
                    "coverage_plan": r["coverage_plan"],
                    "raw_logit": r.get("raw_logit", 1.0),
                    "payload": {
                        "vehicle": {
                            "vehicle_age_years": r["vehicle_age_years"],
                            "annual_km_wan": r["annual_mileage_km"] / 10000.0,
                        },
                        "risk": {
                            "prior_claims_3y": r["prior_claims_3y"],
                            "ncd_factor": r["ncd_factor"],
                        },
                        "policy": {"insured_amount_cny": r["insured_amount_cny"]},
                    },
                }
            )
        return out

    def test_normal_traffic_never_trips_and_second_pass_hits_cache(self) -> None:
        """正常流量反复过窗仍保持 CLOSED，且同报文二次物化全部缓存命中。"""
        envelopes = self._normal_envelopes(4, "NORM")
        first = self.orch.materialize_envelopes(envelopes)
        self.assertEqual(first["circuit_watch"]["circuit"]["state"], "CLOSED")
        for item in first["materialized_frames"]:
            self.assertEqual(item["frame"]["circuit_state"], "CLOSED")
            self.assertEqual(item["frame"]["fallback_level"], "L0_NONE")

        # 连续小批分布内流量填满滚动窗后仍不得误熔断
        last = None
        for batch in range(5):
            last = self.orch.materialize_envelopes(
                self._in_distribution_envelopes(6, f"FILL{batch}", offset=(batch * 6) % 12)
            )
        assert last is not None
        self.assertEqual(last["circuit_watch"]["evaluation_mode"], "ROLLING_WINDOW")
        self.assertEqual(last["circuit_watch"]["circuit"]["state"], "CLOSED")
        self.assertLess(last["drift_report"]["max_psi"], 0.12)

        second = self.orch.materialize_envelopes(envelopes)
        self.assertEqual(
            [item["cache_disposition"] for item in second["materialized_frames"]],
            ["HIT", "HIT", "HIT", "HIT"],
        )

    def test_open_circuit_contracts_confidence_and_writes_lineage(self) -> None:
        """熔断开启联动下游置信收缩至群体先验，且熔断态写入血缘台账。"""
        out = self.orch.materialize_envelopes(_mild_shift_envelopes(8, "OPEN"))
        self.assertEqual(out["circuit_watch"]["circuit"]["state"], "OPEN_FALLBACK")
        self.assertEqual(out["circuit_watch"]["transition"]["to_state"], "OPEN_FALLBACK")

        for item in out["materialized_frames"]:
            frame = item["frame"]
            self.assertEqual(frame["circuit_state"], "OPEN_FALLBACK")
            # 置信收缩：熔断开启时收紧至匹配群体静默先验（T1_METRO/SUV_NEV/FULL = 0.74）
            self.assertAlmostEqual(frame["effective_renewal_confidence"], 0.74, places=6)
            self.assertNotEqual(frame["fallback_level"], "L0_NONE")
            self.assertTrue(len(frame["fallback_fields"]) >= 1)

        # 血缘台账逐帧记录熔断态
        records = self.orch.lineage_db.query_records()
        open_records = [r for r in records if r.circuit_state == "OPEN_FALLBACK"]
        self.assertEqual(len(open_records), 8)
        # 熔断迁移审计事件落盘
        events = [
            e for e in self.orch.lineage_db.list_audit_events()
            if e.event_type == "CIRCUIT_STATE_TRANSITION"
        ]
        self.assertTrue(any(e.detail["to_state"] == "OPEN_FALLBACK" for e in events))

    def test_probe_state_shrinks_confidence_then_recovers_via_materialize(self) -> None:
        """探测窗内置信度向群体先验收缩，连续验稳退回常态后恢复校准置信。"""
        self.orch.materialize_envelopes(_mild_shift_envelopes(8, "TRIP"))

        probe = self.orch.materialize_envelopes(self._normal_envelopes(8, "PROBE", logit=3.0))
        self.assertEqual(probe["circuit_watch"]["circuit"]["state"], "HALF_OPEN_DEGRADED")
        self.assertEqual(probe["circuit_watch"]["circuit"]["probe_stable_count"], 1)

        temperature = self.orch.calibration.temperature
        calibrated = round(1.0 / (1.0 + math.exp(-3.0 / temperature)), 6)
        edition = self.orch.schema_map.resolve_active_edition(
            self.orch.contract_family, self.orch.default_active_ts
        )
        artifact = self.orch.get_or_fit_artifact(edition)
        oof_prior = artifact.cohort_target_encodings["T1_METRO|SUV_NEV"]
        expected_probe_conf = round(0.7 * calibrated + 0.3 * oof_prior, 6)

        probe_frame = probe["materialized_frames"][0]["frame"]
        self.assertEqual(probe_frame["circuit_state"], "HALF_OPEN_DEGRADED")
        self.assertAlmostEqual(
            probe_frame["effective_renewal_confidence"], expected_probe_conf, places=6
        )
        self.assertLess(probe_frame["effective_renewal_confidence"], calibrated)

        recovered = self.orch.materialize_envelopes(self._normal_envelopes(8, "STEADY", logit=3.0))
        self.assertEqual(recovered["circuit_watch"]["circuit"]["state"], "CLOSED")
        closed_frame = recovered["materialized_frames"][0]["frame"]
        self.assertEqual(closed_frame["circuit_state"], "CLOSED")
        self.assertEqual(closed_frame["fallback_level"], "L0_NONE")
        self.assertAlmostEqual(
            closed_frame["effective_renewal_confidence"], calibrated, places=6
        )
        self.assertGreater(
            closed_frame["effective_renewal_confidence"],
            probe_frame["effective_renewal_confidence"],
        )

        # 全链路血缘覆盖三种熔断态
        states = {r.circuit_state for r in self.orch.lineage_db.query_records()}
        self.assertIn("OPEN_FALLBACK", states)
        self.assertIn("HALF_OPEN_DEGRADED", states)
        self.assertIn("CLOSED", states)


if __name__ == "__main__":
    unittest.main()
