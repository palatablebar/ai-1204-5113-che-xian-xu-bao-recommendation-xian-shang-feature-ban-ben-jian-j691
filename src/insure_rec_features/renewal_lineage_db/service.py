"""M7 续保特征血缘与审计台账公开服务门面。"""

from __future__ import annotations

from pathlib import Path

from insure_rec_features.actuarial_schema_map.contracts import EditionUpgradeResult
from insure_rec_features.core.feature_wal_db import FeatureWalStore
from insure_rec_features.renewal_lineage_db.contracts import (
    EditionAuditEvent,
    LineageAuditReport,
    RenewalLineageRecord,
)
from insure_rec_features.renewal_lineage_db.lineage_ledger import RenewalLineageLedger
from insure_rec_features.underwrite_feat_cache.contracts import CacheLookupResult


class RenewalLineageDbService:
    """对外提供血缘落账、升版审计事件追踪、条件查询及原子 JSON 报告导出。"""

    def __init__(self, store: FeatureWalStore) -> None:
        self._ledger = RenewalLineageLedger(store)

    def record_materialization(
        self,
        cache_result: CacheLookupResult,
        recorded_at: str | None = None,
    ) -> RenewalLineageRecord:
        return self._ledger.append_from_cache_result(cache_result, recorded_at=recorded_at)

    def record_edition_upgrade(
        self,
        upgrade: EditionUpgradeResult,
        evicted_cache_entries: int,
        recorded_at: str | None = None,
    ) -> EditionAuditEvent:
        return self._ledger.append_edition_upgrade_event(
            upgrade=upgrade,
            evicted_cache_entries=evicted_cache_entries,
            recorded_at=recorded_at,
        )

    def query_records(
        self,
        *,
        policy_id: str | None = None,
        edition_id: str | None = None,
        limit: int = 100,
    ) -> list[RenewalLineageRecord]:
        return self._ledger.query_lineage(
            policy_id=policy_id,
            edition_id=edition_id,
            limit=limit,
        )

    def list_audit_events(self, limit: int = 50) -> list[EditionAuditEvent]:
        return self._ledger.list_audit_events(limit=limit)

    def summarize_audit(self, recent_limit: int = 20) -> LineageAuditReport:
        return self._ledger.build_audit_report(recent_limit=recent_limit)

    def write_atomic_audit_report(
        self,
        output_path: str | Path,
        recent_limit: int = 50,
    ) -> tuple[Path, LineageAuditReport]:
        return self._ledger.export_atomic_report(output_path, recent_limit=recent_limit)
