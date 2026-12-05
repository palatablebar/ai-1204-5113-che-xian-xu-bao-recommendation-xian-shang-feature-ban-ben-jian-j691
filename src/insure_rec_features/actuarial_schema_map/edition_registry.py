"""M2 核保特征契约版本注册表引擎：半开区间判重与 SQLite WAL 乐观锁升版。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import (
    AliasMappingRule,
    EditionUpgradeResult,
    EffectiveWindowOverlapError,
    SchemaEditionSnapshot,
    SchemaResolutionError,
    StaleEditionConflictError,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore, canonical_sha256


def parse_utc_iso(ts_text: str) -> datetime:
    """解析 ISO-8601 时间戳并统一转换至 UTC aware datetime。"""
    normalized = ts_text.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def intervals_overlap_half_open(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> bool:
    """判断两个半开区间 [start_a, end_a) 与 [start_b, end_b) 是否存在交集。"""
    return start_a < end_b and start_b < end_a


def compute_edition_digest(
    schema_version: str,
    field_aliases: Mapping[str, Mapping[str, Any]],
    binning_edges: Mapping[str, Sequence[float]],
    standardized_features: Sequence[str],
) -> str:
    """对核保特征契约的可影响线上计算结果的全部字段计算规范 SHA-256 摘要。"""
    canonical_payload = {
        "schema_version": schema_version,
        "field_aliases": {
            str(k): {
                "target": str(v["target"]),
                "scale": round(float(v.get("scale", 1.0)), 12),
            }
            for k, v in sorted(field_aliases.items())
        },
        "binning_edges": {
            str(k): [float(edge) for edge in edges]
            for k, edges in sorted(binning_edges.items())
        },
        "standardized_features": [str(f) for f in standardized_features],
    }
    return canonical_sha256(canonical_payload)


def validate_binning_edges(binning_edges: Mapping[str, Sequence[float]]) -> dict[str, list[float]]:
    """校验分箱边界严格递增且至少包含两个端点。"""
    validated: dict[str, list[float]] = {}
    for feat, edges in binning_edges.items():
        edge_list = [float(x) for x in edges]
        if len(edge_list) < 2:
            raise ValueError(f"特征 {feat} 分箱边界至少需要 2 个切点")
        for idx in range(len(edge_list) - 1):
            if edge_list[idx] >= edge_list[idx + 1]:
                raise ValueError(f"特征 {feat} 分箱边界必须严格递增: {edge_list}")
        validated[str(feat)] = edge_list
    return validated


class ActuarialEditionRegistry:
    """基于 SQLite WAL 的多版本核保特征契约注册表。"""

    def __init__(self, store: FeatureWalStore) -> None:
        self.store = store

    def _row_to_snapshot(self, row: Mapping[str, Any]) -> SchemaEditionSnapshot:
        payload = json.loads(row["payload_json"])
        aliases: dict[str, AliasMappingRule] = {}
        for src_key, rule in payload.get("field_aliases", {}).items():
            aliases[str(src_key)] = AliasMappingRule(
                source_field=str(src_key),
                target_field=str(rule["target"]),
                scale=float(rule.get("scale", 1.0)),
            )
        edges = {
            str(feat): tuple(float(e) for e in vals)
            for feat, vals in payload.get("binning_edges", {}).items()
        }
        std_feats = tuple(str(x) for x in payload.get("standardized_features", []))
        return SchemaEditionSnapshot(
            edition_id=str(row["edition_id"]),
            contract_family=str(row["contract_family"]),
            schema_version=str(row["schema_version"]),
            lock_version=int(row["lock_version"]),
            effective_from=str(row["effective_from"]),
            effective_until=str(row["effective_until"]),
            config_digest=str(row["config_digest"]),
            field_aliases=aliases,
            binning_edges=edges,
            standardized_features=std_feats,
            updated_at=str(row["updated_at"]),
        )

    def register_edition(
        self,
        *,
        edition_id: str,
        contract_family: str,
        schema_version: str,
        effective_from: str,
        effective_until: str,
        field_aliases: Mapping[str, Mapping[str, Any]],
        binning_edges: Mapping[str, Sequence[float]],
        standardized_features: Sequence[str],
        updated_at: str | None = None,
    ) -> SchemaEditionSnapshot:
        """注册新版本核保契约，严格拦截半开生效区间重叠。"""
        start_dt = parse_utc_iso(effective_from)
        end_dt = parse_utc_iso(effective_until)
        if start_dt >= end_dt:
            raise ValueError(
                f"无效半开区间: effective_from({effective_from}) 必须严格早于 effective_until({effective_until})"
            )
        clean_edges = validate_binning_edges(binning_edges)
        digest = compute_edition_digest(
            schema_version=schema_version,
            field_aliases=field_aliases,
            binning_edges=clean_edges,
            standardized_features=standardized_features,
        )
        now_ts = updated_at or format_utc_iso(datetime.now(timezone.utc))
        payload_obj = {
            "field_aliases": {
                str(k): {"target": str(v["target"]), "scale": float(v.get("scale", 1.0))}
                for k, v in field_aliases.items()
            },
            "binning_edges": clean_edges,
            "standardized_features": [str(f) for f in standardized_features],
        }

        with self.store.write_transaction() as conn:
            existing_rows = conn.execute(
                """
                SELECT edition_id, effective_from, effective_until
                FROM actuarial_editions
                WHERE contract_family = ? AND edition_id != ?
                ORDER BY effective_from ASC
                """,
                (contract_family, edition_id),
            ).fetchall()

            overlapping: list[str] = []
            for row in existing_rows:
                ex_start = parse_utc_iso(row["effective_from"])
                ex_end = parse_utc_iso(row["effective_until"])
                if intervals_overlap_half_open(start_dt, end_dt, ex_start, ex_end):
                    overlapping.append(
                        f"{row['edition_id']}[{row['effective_from']},{row['effective_until']})"
                    )
            if overlapping:
                raise EffectiveWindowOverlapError(edition_id, overlapping)

            already = conn.execute(
                "SELECT edition_id FROM actuarial_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if already is not None:
                raise ValueError(f"版本 {edition_id} 已存在，请通过 upgrade_edition 执行乐观锁升版")

            conn.execute(
                """
                INSERT INTO actuarial_editions (
                    edition_id, contract_family, schema_version, lock_version,
                    effective_from, effective_until, config_digest, payload_json, updated_at
                ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?)
                """,
                (
                    edition_id,
                    contract_family,
                    schema_version,
                    format_utc_iso(start_dt),
                    format_utc_iso(end_dt),
                    digest,
                    json.dumps(payload_obj, ensure_ascii=False, sort_keys=True),
                    now_ts,
                ),
            )
            saved = conn.execute(
                "SELECT * FROM actuarial_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
        return self._row_to_snapshot(saved)

    def upgrade_edition(
        self,
        *,
        edition_id: str,
        expected_lock_version: int,
        new_binning_edges: Mapping[str, Sequence[float]] | None = None,
        new_field_aliases: Mapping[str, Mapping[str, Any]] | None = None,
        new_effective_until: str | None = None,
        updated_at: str | None = None,
    ) -> EditionUpgradeResult:
        """基于乐观锁（lock_version）原子升级契约配置并阻断陈旧提交。"""
        now_ts = updated_at or format_utc_iso(datetime.now(timezone.utc))

        with self.store.write_transaction() as conn:
            current = conn.execute(
                "SELECT * FROM actuarial_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if current is None:
                raise SchemaResolutionError(f"未找到待升级的契约版本: {edition_id}")

            actual_lock = int(current["lock_version"])
            if actual_lock != expected_lock_version:
                raise StaleEditionConflictError(edition_id, expected_lock_version, actual_lock)

            payload_obj = json.loads(current["payload_json"])
            old_edges = {k: list(v) for k, v in payload_obj["binning_edges"].items()}
            merged_edges = dict(old_edges)
            if new_binning_edges is not None:
                for k, v in validate_binning_edges(new_binning_edges).items():
                    merged_edges[k] = v

            merged_aliases = dict(payload_obj["field_aliases"])
            if new_field_aliases is not None:
                for k, v in new_field_aliases.items():
                    merged_aliases[str(k)] = {
                        "target": str(v["target"]),
                        "scale": float(v.get("scale", 1.0)),
                    }

            start_dt = parse_utc_iso(current["effective_from"])
            end_str = current["effective_until"]
            if new_effective_until is not None:
                new_end_dt = parse_utc_iso(new_effective_until)
                if start_dt >= new_end_dt:
                    raise ValueError("新 effective_until 必须晚于 effective_from")
                siblings = conn.execute(
                    """
                    SELECT edition_id, effective_from, effective_until
                    FROM actuarial_editions
                    WHERE contract_family = ? AND edition_id != ?
                    """,
                    (current["contract_family"], edition_id),
                ).fetchall()
                conflicts = [
                    f"{s['edition_id']}[{s['effective_from']},{s['effective_until']})"
                    for s in siblings
                    if intervals_overlap_half_open(
                        start_dt,
                        new_end_dt,
                        parse_utc_iso(s["effective_from"]),
                        parse_utc_iso(s["effective_until"]),
                    )
                ]
                if conflicts:
                    raise EffectiveWindowOverlapError(edition_id, conflicts)
                end_str = format_utc_iso(new_end_dt)

            new_payload = {
                "field_aliases": merged_aliases,
                "binning_edges": merged_edges,
                "standardized_features": payload_obj["standardized_features"],
            }
            new_digest = compute_edition_digest(
                schema_version=str(current["schema_version"]),
                field_aliases=merged_aliases,
                binning_edges=merged_edges,
                standardized_features=payload_obj["standardized_features"],
            )

            cursor = conn.execute(
                """
                UPDATE actuarial_editions
                SET lock_version = lock_version + 1,
                    effective_until = ?,
                    config_digest = ?,
                    payload_json = ?,
                    updated_at = ?
                WHERE edition_id = ? AND lock_version = ?
                """,
                (
                    end_str,
                    new_digest,
                    json.dumps(new_payload, ensure_ascii=False, sort_keys=True),
                    now_ts,
                    edition_id,
                    expected_lock_version,
                ),
            )
            if cursor.rowcount != 1:
                latest = conn.execute(
                    "SELECT lock_version FROM actuarial_editions WHERE edition_id = ?",
                    (edition_id,),
                ).fetchone()
                raise StaleEditionConflictError(
                    edition_id,
                    expected_lock_version,
                    int(latest["lock_version"]) if latest else -1,
                )
            updated_row = conn.execute(
                "SELECT * FROM actuarial_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()

        changed_features = tuple(
            sorted(
                feat
                for feat in set(old_edges) | set(merged_edges)
                if old_edges.get(feat) != merged_edges.get(feat)
            )
        )
        snapshot = self._row_to_snapshot(updated_row)
        return EditionUpgradeResult(
            edition_id=edition_id,
            previous_lock_version=actual_lock,
            new_lock_version=snapshot.lock_version,
            previous_digest=str(current["config_digest"]),
            new_digest=snapshot.config_digest,
            changed_features=changed_features,
            snapshot=snapshot,
        )

    def resolve_at(self, contract_family: str, event_ts: str) -> SchemaEditionSnapshot:
        """按半开区间 [effective_from, effective_until) 确定性检索单一生效版本。"""
        query_dt = parse_utc_iso(event_ts)
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM actuarial_editions
                WHERE contract_family = ?
                ORDER BY effective_from ASC
                """,
                (contract_family,),
            ).fetchall()

        matched: list[SchemaEditionSnapshot] = []
        for row in rows:
            st = parse_utc_iso(row["effective_from"])
            ed = parse_utc_iso(row["effective_until"])
            if st <= query_dt < ed:
                matched.append(self._row_to_snapshot(row))

        if not matched:
            raise SchemaResolutionError(
                f"时间 {event_ts} 在契约族 {contract_family} 中无生效版本"
            )
        if len(matched) > 1:
            raise EffectiveWindowOverlapError(
                matched[0].edition_id,
                [m.edition_id for m in matched[1:]],
            )
        return matched[0]

    def get_by_id(self, edition_id: str) -> SchemaEditionSnapshot:
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM actuarial_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
        if row is None:
            raise SchemaResolutionError(f"未找到契约版本: {edition_id}")
        return self._row_to_snapshot(row)

    def list_editions(self, contract_family: str | None = None) -> list[SchemaEditionSnapshot]:
        with self.store.read_connection() as conn:
            if contract_family:
                rows = conn.execute(
                    """
                    SELECT * FROM actuarial_editions
                    WHERE contract_family = ?
                    ORDER BY effective_from ASC
                    """,
                    (contract_family,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM actuarial_editions ORDER BY contract_family, effective_from ASC"
                ).fetchall()
        return [self._row_to_snapshot(r) for r in rows]
