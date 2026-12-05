"""M7 续保特征血缘 SQLite WAL 持久化台账与原子报告引擎。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping
import uuid

from insure_rec_features.actuarial_schema_map.contracts import EditionUpgradeResult
from insure_rec_features.cohort_fallback_bank.contracts import FallbackLevel
from insure_rec_features.core.feature_wal_db import (
    FeatureWalStore,
    atomic_write_json,
    canonical_sha256,
)
from insure_rec_features.renewal_lineage_db.contracts import (
    EditionAuditEvent,
    LineageAuditReport,
    RenewalLineageRecord,
)
from insure_rec_features.underwrite_feat_cache.contracts import CacheLookupResult


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RenewalLineageLedger:
    """在 SQLite WAL 中落账每一次特征帧物化血缘与契约版本变更审计事件。"""

    def __init__(self, store: FeatureWalStore) -> None:
        self.store = store

    def _row_to_record(self, row: Mapping[str, Any]) -> RenewalLineageRecord:
        fallback_fields = tuple(json.loads(row["fallback_fields_json"]))
        return RenewalLineageRecord(
            lineage_id=str(row["lineage_id"]),
            policy_id=str(row["policy_id"]),
            wire_version=str(row["wire_version"]),
            edition_id=str(row["edition_id"]),
            schema_version=str(row["schema_version"]),
            config_digest=str(row["config_digest"]),
            binning_digest=str(row["binning_digest"]),
            cache_disposition=str(row["cache_disposition"]),
            circuit_state=str(row["circuit_state"]),
            ood_rejected=bool(int(row["ood_rejected"])),
            fallback_level=str(row["fallback_level"]),
            fallback_fields=fallback_fields,
            frame_digest=str(row["frame_digest"]),
            recorded_at=str(row["recorded_at"]),
        )

    def append_from_cache_result(
        self,
        cache_result: CacheLookupResult,
        recorded_at: str | None = None,
    ) -> RenewalLineageRecord:
        """从缓存物化回执中提取完整版本、降级与帧摘要并持久化到 WAL 台账。"""
        frame = cache_result.frame_payload
        lineage_id = f"lin_{uuid.uuid4().hex[:16]}"
        ts = recorded_at or _utc_now()
        frame_digest = canonical_sha256(frame)
        fallback_fields = [str(f) for f in frame.get("fallback_fields", [])]

        with self.store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO renewal_frame_lineage (
                    lineage_id, policy_id, wire_version, edition_id, schema_version,
                    config_digest, binning_digest, cache_disposition, circuit_state,
                    ood_rejected, fallback_level, fallback_fields_json, frame_digest, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lineage_id,
                    str(frame["policy_id"]),
                    str(frame["wire_version"]),
                    str(cache_result.edition_id),
                    str(frame["schema_version"]),
                    str(cache_result.config_digest),
                    str(cache_result.binning_digest),
                    cache_result.disposition.value,
                    str(frame["circuit_state"]),
                    1 if bool(frame.get("ood_rejected", False)) else 0,
                    str(frame["fallback_level"]),
                    json.dumps(fallback_fields, ensure_ascii=False),
                    frame_digest,
                    ts,
                ),
            )
            saved = conn.execute(
                "SELECT * FROM renewal_frame_lineage WHERE lineage_id = ?",
                (lineage_id,),
            ).fetchone()
        return self._row_to_record(saved)

    def append_edition_upgrade_event(
        self,
        upgrade: EditionUpgradeResult,
        evicted_cache_entries: int,
        recorded_at: str | None = None,
    ) -> EditionAuditEvent:
        """记录核保契约版本升版及联动的缓存清退数量。"""
        event_id = f"evt_{uuid.uuid4().hex[:16]}"
        ts = recorded_at or _utc_now()
        detail = {
            "previous_lock_version": upgrade.previous_lock_version,
            "new_lock_version": upgrade.new_lock_version,
            "previous_digest": upgrade.previous_digest,
            "new_digest": upgrade.new_digest,
            "changed_features": list(upgrade.changed_features),
            "evicted_cache_entries": int(evicted_cache_entries),
        }
        with self.store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO edition_audit_events (
                    event_id, event_type, edition_id, detail_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    "EDITION_UPGRADED",
                    upgrade.edition_id,
                    json.dumps(detail, ensure_ascii=False, sort_keys=True),
                    ts,
                ),
            )
        return EditionAuditEvent(
            event_id=event_id,
            event_type="EDITION_UPGRADED",
            edition_id=upgrade.edition_id,
            detail=detail,
            recorded_at=ts,
        )

    def query_lineage(
        self,
        *,
        policy_id: str | None = None,
        edition_id: str | None = None,
        limit: int = 100,
    ) -> list[RenewalLineageRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if policy_id:
            clauses.append("policy_id = ?")
            params.append(policy_id)
        if edition_id:
            clauses.append("edition_id = ?")
            params.append(edition_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM renewal_frame_lineage
            {where_sql}
            ORDER BY rowid DESC
            LIMIT ?
        """
        params.append(max(1, int(limit)))
        with self.store.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_audit_events(self, limit: int = 50) -> list[EditionAuditEvent]:
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM edition_audit_events
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            EditionAuditEvent(
                event_id=str(r["event_id"]),
                event_type=str(r["event_type"]),
                edition_id=str(r["edition_id"]),
                detail=json.loads(r["detail_json"]),
                recorded_at=str(r["recorded_at"]),
            )
            for r in rows
        ]

    def build_audit_report(self, recent_limit: int = 20) -> LineageAuditReport:
        """聚合全量血缘台账，生成守恒对账统计与确定性报告摘要。"""
        with self.store.read_connection() as conn:
            all_rows = conn.execute(
                "SELECT * FROM renewal_frame_lineage ORDER BY rowid ASC"
            ).fetchall()
            evt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM edition_audit_events"
            ).fetchone()
            audit_event_count = int(evt_row["cnt"]) if evt_row else 0

        records = [self._row_to_record(r) for r in all_rows]
        cache_counts: dict[str, int] = {}
        fallback_counts: dict[str, int] = {}
        edition_counts: dict[str, int] = {}
        wire_counts: dict[str, int] = {}
        ood_count = 0
        degraded_count = 0

        for rec in records:
            cache_counts[rec.cache_disposition] = cache_counts.get(rec.cache_disposition, 0) + 1
            fallback_counts[rec.fallback_level] = fallback_counts.get(rec.fallback_level, 0) + 1
            edition_counts[rec.edition_id] = edition_counts.get(rec.edition_id, 0) + 1
            wire_counts[rec.wire_version] = wire_counts.get(rec.wire_version, 0) + 1
            if rec.ood_rejected:
                ood_count += 1
            if rec.fallback_level != FallbackLevel.L0_NONE.value:
                degraded_count += 1

        summary_for_digest = {
            "total_records": len(records),
            "ood_rejected_count": ood_count,
            "degraded_fallback_count": degraded_count,
            "cache_disposition_counts": cache_counts,
            "fallback_level_counts": fallback_counts,
            "edition_counts": edition_counts,
            "wire_version_counts": wire_counts,
            "audit_event_count": audit_event_count,
            "frame_digests": [r.frame_digest for r in records],
        }
        report_digest = canonical_sha256(summary_for_digest)
        recent = tuple(records[-max(1, int(recent_limit)):]) if records else ()

        return LineageAuditReport(
            total_records=len(records),
            ood_rejected_count=ood_count,
            degraded_fallback_count=degraded_count,
            cache_disposition_counts=dict(sorted(cache_counts.items())),
            fallback_level_counts=dict(sorted(fallback_counts.items())),
            edition_counts=dict(sorted(edition_counts.items())),
            wire_version_counts=dict(sorted(wire_counts.items())),
            audit_event_count=audit_event_count,
            report_digest=report_digest,
            recent_records=recent,
        )

    def export_atomic_report(self, output_path: str | Path, recent_limit: int = 50) -> tuple[Path, LineageAuditReport]:
        """生成血缘审计报告并通过原子替换安全落盘为 JSON 文件。"""
        report = self.build_audit_report(recent_limit=recent_limit)
        payload = {
            "report": report.to_dict(),
            "audit_events": [e.to_dict() for e in self.list_audit_events(limit=recent_limit)],
        }
        written = atomic_write_json(output_path, payload)
        return written, report
