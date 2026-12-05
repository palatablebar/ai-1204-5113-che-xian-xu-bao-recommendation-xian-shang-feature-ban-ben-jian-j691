"""M6 特征帧缓存失效与重建控制公开服务门面。"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import BinningArtifact
from insure_rec_features.cohort_fallback_bank.contracts import MaterializedFeatureFrame
from insure_rec_features.core.feature_wal_db import FeatureWalStore
from insure_rec_features.underwrite_feat_cache.contracts import (
    CacheLookupResult,
    CacheStatsSnapshot,
)
from insure_rec_features.underwrite_feat_cache.frame_cache import (
    DigestKeyedFrameCache,
    validate_and_toposort_feature_dag,
)


class UnderwriteFeatCacheService:
    """管理基于契约+分箱配置哈希的特征帧缓存、DAG 环校验与升版失效清退。"""

    def __init__(self, store: FeatureWalStore, max_entries: int = 512) -> None:
        self._cache = DigestKeyedFrameCache(store=store, max_entries=max_entries)

    def verify_feature_dag(
        self,
        dependency_graph: Mapping[str, Sequence[str]],
    ) -> tuple[tuple[str, ...], str]:
        return validate_and_toposort_feature_dag(dependency_graph)

    def fetch_or_materialize(
        self,
        *,
        policy_id: str,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
        input_digest: str,
        builder: Callable[[], MaterializedFeatureFrame],
        dependency_graph: Mapping[str, Sequence[str]] | None = None,
    ) -> CacheLookupResult:
        return self._cache.get_or_build(
            policy_id=policy_id,
            edition=edition,
            artifact=artifact,
            input_digest=input_digest,
            builder=builder,
            dependency_graph=dependency_graph,
        )

    def invalidate_on_edition_upgrade(
        self,
        edition_id: str,
        active_config_digest: str,
    ) -> int:
        return self._cache.purge_stale_for_edition(edition_id, active_config_digest)

    def get_stats(self) -> CacheStatsSnapshot:
        return self._cache.stats()
