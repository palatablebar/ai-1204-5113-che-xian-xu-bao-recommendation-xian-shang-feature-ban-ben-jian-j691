"""M6 特征帧缓存引擎：多阶段特征 DAG 环检测与契约/分箱摘要失效重建。"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
from typing import Any, Callable, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import BinningArtifact
from insure_rec_features.cohort_fallback_bank.contracts import MaterializedFeatureFrame
from insure_rec_features.core.feature_wal_db import FeatureWalStore, canonical_sha256
from insure_rec_features.underwrite_feat_cache.contracts import (
    CacheDisposition,
    CacheLookupResult,
    CacheStatsSnapshot,
    FeatureGraphCycleError,
)


DEFAULT_FEATURE_DAG: dict[str, tuple[str, ...]] = {
    "vehicle_age_years": (),
    "prior_claims_3y": (),
    "annual_mileage_km": (),
    "ncd_factor": (),
    "insured_amount_cny": (),
    "vehicle_age_bin": ("vehicle_age_years",),
    "claims_bin": ("prior_claims_3y",),
    "mileage_bin": ("annual_mileage_km",),
    "risk_intensity": ("prior_claims_3y", "vehicle_age_years", "annual_mileage_km"),
    "renewal_feature_frame": (
        "vehicle_age_bin",
        "claims_bin",
        "mileage_bin",
        "risk_intensity",
        "ncd_factor",
        "insured_amount_cny",
    ),
}


def validate_and_toposort_feature_dag(
    dependency_graph: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], str]:
    """执行三色 DFS 环检测与确定性拓扑排序，存在环依赖立即抛出路径。"""
    all_nodes: set[str] = set(dependency_graph.keys())
    for deps in dependency_graph.values():
        all_nodes.update(deps)

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    topo_order: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(dependency_graph.get(node, ())):
            st = state.get(dep, 0)
            if st == 1:
                idx = stack.index(dep)
                raise FeatureGraphCycleError(stack[idx:] + [dep])
            if st == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2
        topo_order.append(node)

    for node in sorted(all_nodes):
        if state.get(node, 0) == 0:
            dfs(node)

    canonical_graph = {
        node: sorted(str(d) for d in dependency_graph.get(node, ()))
        for node in sorted(all_nodes)
    }
    dag_digest = canonical_sha256(canonical_graph)
    return tuple(topo_order), dag_digest


def build_frame_cache_key(
    *,
    policy_id: str,
    edition_id: str,
    config_digest: str,
    binning_digest: str,
    dag_digest: str,
    input_digest: str,
) -> str:
    """将保单键、契约版本、配置哈希、分箱哈希、计算图哈希与输入报文摘要绑定为唯一缓存键。"""
    return canonical_sha256(
        {
            "policy_id": policy_id,
            "edition_id": edition_id,
            "config_digest": config_digest,
            "binning_digest": binning_digest,
            "dag_digest": dag_digest,
            "input_digest": input_digest,
        }
    )


class DigestKeyedFrameCache:
    """结合内存 LRU 与 SQLite WAL 持久化的配置摘要失效特征帧缓存。"""

    def __init__(self, store: FeatureWalStore, max_entries: int = 512) -> None:
        self.store = store
        self.max_entries = max(16, int(max_entries))
        self._mem: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._stale_invalidations = 0

    def _put_mem(self, cache_key: str, payload: dict[str, Any]) -> None:
        self._mem[cache_key] = payload
        self._mem.move_to_end(cache_key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    def _find_stale_keys_for_policy(
        self,
        policy_id: str,
        active_cache_key: str,
    ) -> list[str]:
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT cache_key FROM feature_frame_cache_meta
                WHERE policy_id = ? AND cache_key != ?
                """,
                (policy_id, active_cache_key),
            ).fetchall()
        return [str(r["cache_key"]) for r in rows]

    def get_or_build(
        self,
        *,
        policy_id: str,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
        input_digest: str,
        builder: Callable[[], MaterializedFeatureFrame],
        dependency_graph: Mapping[str, Sequence[str]] | None = None,
    ) -> CacheLookupResult:
        """检索摘要匹配的缓存帧；若上游契约或分箱配置变更则自动淘汰旧帧并重建。"""
        graph = dependency_graph if dependency_graph is not None else DEFAULT_FEATURE_DAG
        _, dag_digest = validate_and_toposort_feature_dag(graph)

        cache_key = build_frame_cache_key(
            policy_id=policy_id,
            edition_id=edition.edition_id,
            config_digest=edition.config_digest,
            binning_digest=artifact.binning_digest,
            dag_digest=dag_digest,
            input_digest=input_digest,
        )

        # 1. 优先命中内存 LRU
        if cache_key in self._mem:
            self._mem.move_to_end(cache_key)
            self._hits += 1
            with self.store.write_transaction() as conn:
                conn.execute(
                    "UPDATE feature_frame_cache_meta SET hit_count = hit_count + 1 WHERE cache_key = ?",
                    (cache_key,),
                )
            return CacheLookupResult(
                cache_key=cache_key,
                policy_id=policy_id,
                edition_id=edition.edition_id,
                config_digest=edition.config_digest,
                binning_digest=artifact.binning_digest,
                disposition=CacheDisposition.HIT,
                invalidated_previous_keys=(),
                frame_payload=dict(self._mem[cache_key]),
            )

        # 2. 次级检索 SQLite WAL（确保跨进程或重启后仍校验完整摘要）
        with self.store.read_connection() as conn:
            row = conn.execute(
                """
                SELECT frame_json, edition_id, config_digest, binning_digest
                FROM feature_frame_cache_meta
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()

        if (
            row is not None
            and str(row["edition_id"]) == edition.edition_id
            and str(row["config_digest"]) == edition.config_digest
            and str(row["binning_digest"]) == artifact.binning_digest
        ):
            payload = json.loads(row["frame_json"])
            self._put_mem(cache_key, payload)
            self._hits += 1
            with self.store.write_transaction() as conn:
                conn.execute(
                    "UPDATE feature_frame_cache_meta SET hit_count = hit_count + 1 WHERE cache_key = ?",
                    (cache_key,),
                )
            return CacheLookupResult(
                cache_key=cache_key,
                policy_id=policy_id,
                edition_id=edition.edition_id,
                config_digest=edition.config_digest,
                binning_digest=artifact.binning_digest,
                disposition=CacheDisposition.HIT,
                invalidated_previous_keys=(),
                frame_payload=dict(payload),
            )

        # 3. 缓存未命中：检查该保单是否存在陈旧摘要条目并执行显式失效
        stale_keys = self._find_stale_keys_for_policy(policy_id, cache_key)
        frame = builder()
        payload = frame.to_dict()
        now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self.store.write_transaction() as conn:
            for sk in stale_keys:
                conn.execute(
                    "DELETE FROM feature_frame_cache_meta WHERE cache_key = ?",
                    (sk,),
                )
                self._mem.pop(sk, None)
            conn.execute(
                """
                INSERT OR REPLACE INTO feature_frame_cache_meta (
                    cache_key, policy_id, edition_id, config_digest, binning_digest,
                    frame_json, created_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    cache_key,
                    policy_id,
                    edition.edition_id,
                    edition.config_digest,
                    artifact.binning_digest,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    now_ts,
                ),
            )

        self._put_mem(cache_key, payload)
        if stale_keys:
            self._stale_invalidations += len(stale_keys)
            disposition = CacheDisposition.INVALIDATED_REBUILT
        else:
            self._misses += 1
            disposition = CacheDisposition.MISS_BUILT

        return CacheLookupResult(
            cache_key=cache_key,
            policy_id=policy_id,
            edition_id=edition.edition_id,
            config_digest=edition.config_digest,
            binning_digest=artifact.binning_digest,
            disposition=disposition,
            invalidated_previous_keys=tuple(stale_keys),
            frame_payload=dict(payload),
        )

    def purge_stale_for_edition(
        self,
        edition_id: str,
        active_config_digest: str,
    ) -> int:
        """契约升级后按 edition_id 批量清退旧 config_digest 缓存条目。"""
        with self.store.write_transaction() as conn:
            stale_rows = conn.execute(
                """
                SELECT cache_key FROM feature_frame_cache_meta
                WHERE edition_id = ? AND config_digest != ?
                """,
                (edition_id, active_config_digest),
            ).fetchall()
            keys = [str(r["cache_key"]) for r in stale_rows]
            if keys:
                conn.execute(
                    """
                    DELETE FROM feature_frame_cache_meta
                    WHERE edition_id = ? AND config_digest != ?
                    """,
                    (edition_id, active_config_digest),
                )
        for key in keys:
            self._mem.pop(key, None)
        self._stale_invalidations += len(keys)
        return len(keys)

    def stats(self) -> CacheStatsSnapshot:
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feature_frame_cache_meta"
            ).fetchone()
            wal_entries = int(row["cnt"]) if row else 0
        return CacheStatsSnapshot(
            memory_entries=len(self._mem),
            wal_entries=wal_entries,
            hits=self._hits,
            misses=self._misses,
            stale_invalidations=self._stale_invalidations,
            max_entries=self.max_entries,
        )
