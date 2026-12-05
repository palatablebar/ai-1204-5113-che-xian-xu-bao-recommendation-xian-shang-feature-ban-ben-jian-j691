"""M6 underwrite_feat_cache 单元测试：特征计算图环检测与配置哈希失效重建。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.cohort_fallback_bank import CohortFallbackBankService
from insure_rec_features.core.feature_wal_db import (
    FeatureWalStore,
    canonical_sha256,
    load_policy_config,
)
from insure_rec_features.drift_circuit_watch import DriftCircuitWatchService
from insure_rec_features.policy_wire_parser import PolicyWireParserService
from insure_rec_features.underwrite_feat_cache import (
    CacheDisposition,
    FeatureGraphCycleError,
    UnderwriteFeatCacheService,
)


class TestUnderwriteFeatCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "cache_test.db"
        self.store = FeatureWalStore(self.db_path)
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        self.parser = PolicyWireParserService()
        self.drift_svc = DriftCircuitWatchService.from_policy(self.policy)
        self.fallback_svc = CohortFallbackBankService.from_policy(self.policy)
        self.cache_svc = UnderwriteFeatCacheService(self.store, max_entries=32)

        sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "renewal_realtime_normal.json"
        self.sample_data = json.loads(sample_path.read_text(encoding="utf-8"))
        self.artifact = self.bridge.fit_historical(
            self.edition,
            self.sample_data["historical_training_folds"],
            self.sample_data["train_cutoff_utc"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_materialized(self, env: dict, edition, artifact):
        aligned = self.bridge.align_record(self.parser.parse_single(env), edition, artifact)
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        return self.fallback_svc.apply_fallback(aligned, verdict, edition, artifact)

    def test_cyclic_feature_dag_rejected_with_cycle_path(self) -> None:
        """多阶段特征派生图出现环依赖时必须拒绝并报告环路径。"""
        cyclic_dag = {
            "vehicle_age_bin": ("risk_score",),
            "risk_score": ("claim_intensity",),
            "claim_intensity": ("vehicle_age_bin",),
        }
        with self.assertRaises(FeatureGraphCycleError) as ctx:
            self.cache_svc.verify_feature_dag(cyclic_dag)
        self.assertGreaterEqual(len(ctx.exception.cycle_path), 4)
        self.assertEqual(ctx.exception.cycle_path[0], ctx.exception.cycle_path[-1])

    def test_valid_dag_topological_order_and_digest(self) -> None:
        dag = {
            "raw_age": (),
            "age_bin": ("raw_age",),
            "final_frame": ("age_bin",),
        }
        order, digest = self.cache_svc.verify_feature_dag(dag)
        self.assertLess(order.index("raw_age"), order.index("age_bin"))
        self.assertLess(order.index("age_bin"), order.index("final_frame"))
        self.assertEqual(len(digest), 64)

    def test_miss_then_hit_avoids_recompute(self) -> None:
        env = self.sample_data["live_envelopes"][0]
        calls = {"count": 0}

        def builder():
            calls["count"] += 1
            return self._build_materialized(env, self.edition, self.artifact)

        inp_digest = canonical_sha256(env)
        first = self.cache_svc.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=self.edition,
            artifact=self.artifact,
            input_digest=inp_digest,
            builder=builder,
        )
        second = self.cache_svc.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=self.edition,
            artifact=self.artifact,
            input_digest=inp_digest,
            builder=builder,
        )
        self.assertEqual(first.disposition, CacheDisposition.MISS_BUILT)
        self.assertEqual(second.disposition, CacheDisposition.HIT)
        self.assertEqual(calls["count"], 1)

    def test_config_upgrade_invalidates_stale_cache_and_rebuilds(self) -> None:
        """修改上游契约分箱边界后，绝不复用旧缓存特征，必须淘汰旧键并重建。"""
        env = self.sample_data["live_envelopes"][0]
        inp_digest = canonical_sha256(env)

        first = self.cache_svc.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=self.edition,
            artifact=self.artifact,
            input_digest=inp_digest,
            builder=lambda: self._build_materialized(env, self.edition, self.artifact),
        )
        self.assertEqual(first.disposition, CacheDisposition.MISS_BUILT)
        old_bin = first.frame_payload["bin_indices"]["vehicle_age_years"]

        # 升级契约中 vehicle_age_years 分箱边界，使 2.5 年车龄从 B_01 切换至 B_02
        upgraded = self.schema_svc.upgrade_edition(
            edition_id="ed_v2_2026",
            expected_lock_version=1,
            new_binning_edges={"vehicle_age_years": [0.0, 1.0, 2.0, 4.0, 10.0, 15.0]},
        ).snapshot
        new_artifact = self.bridge.fit_historical(
            upgraded,
            self.sample_data["historical_training_folds"],
            self.sample_data["train_cutoff_utc"],
        )

        rebuilt = self.cache_svc.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=upgraded,
            artifact=new_artifact,
            input_digest=inp_digest,
            builder=lambda: self._build_materialized(env, upgraded, new_artifact),
        )
        self.assertEqual(rebuilt.disposition, CacheDisposition.INVALIDATED_REBUILT)
        self.assertIn(first.cache_key, rebuilt.invalidated_previous_keys)
        self.assertNotEqual(first.cache_key, rebuilt.cache_key)
        self.assertNotEqual(old_bin, rebuilt.frame_payload["bin_indices"]["vehicle_age_years"])

    def test_wal_persistence_hits_across_fresh_cache_instance(self) -> None:
        env = self.sample_data["live_envelopes"][1]
        inp_digest = canonical_sha256(env)
        self.cache_svc.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=self.edition,
            artifact=self.artifact,
            input_digest=inp_digest,
            builder=lambda: self._build_materialized(env, self.edition, self.artifact),
        )

        fresh_cache = UnderwriteFeatCacheService(self.store, max_entries=32)
        calls = {"count": 0}

        def should_not_run():
            calls["count"] += 1
            return self._build_materialized(env, self.edition, self.artifact)

        hit = fresh_cache.fetch_or_materialize(
            policy_id=env["policy_id"],
            edition=self.edition,
            artifact=self.artifact,
            input_digest=inp_digest,
            builder=should_not_run,
        )
        self.assertEqual(hit.disposition, CacheDisposition.HIT)
        self.assertEqual(calls["count"], 0)

    def test_bulk_purge_on_edition_upgrade(self) -> None:
        for env in self.sample_data["live_envelopes"]:
            self.cache_svc.fetch_or_materialize(
                policy_id=env["policy_id"],
                edition=self.edition,
                artifact=self.artifact,
                input_digest=canonical_sha256(env),
                builder=lambda e=env: self._build_materialized(e, self.edition, self.artifact),
            )
        self.assertEqual(self.cache_svc.get_stats().wal_entries, 4)
        evicted = self.cache_svc.invalidate_on_edition_upgrade(
            "ed_v2_2026", "new_digest_after_upgrade"
        )
        self.assertEqual(evicted, 4)
        self.assertEqual(self.cache_svc.get_stats().wal_entries, 0)

    def test_lru_capacity_bound_respected(self) -> None:
        tiny_cache = UnderwriteFeatCacheService(self.store, max_entries=16)
        base_env = self.sample_data["live_envelopes"][0]
        for idx in range(20):
            env = dict(base_env, policy_id=f"LRU-{idx:02d}")
            tiny_cache.fetch_or_materialize(
                policy_id=env["policy_id"],
                edition=self.edition,
                artifact=self.artifact,
                input_digest=canonical_sha256(env),
                builder=lambda e=env: self._build_materialized(e, self.edition, self.artifact),
            )
        self.assertLessEqual(tiny_cache.get_stats().memory_entries, 16)


if __name__ == "__main__":
    unittest.main()
