"""SQLite WAL 基础设施与确定性序列化原语。

为核保契约版本注册表、特征帧缓存元数据及血缘审计台账提供统一的
WAL 模式连接、立即写事务、规范化 JSON 哈希以及原子文件落盘能力。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterator


SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS actuarial_editions (
    edition_id TEXT PRIMARY KEY,
    contract_family TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    lock_version INTEGER NOT NULL DEFAULT 1,
    effective_from TEXT NOT NULL,
    effective_until TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_actuarial_editions_family_window
    ON actuarial_editions(contract_family, effective_from, effective_until);

CREATE TABLE IF NOT EXISTS feature_frame_cache_meta (
    cache_key TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    binning_digest TEXT NOT NULL,
    frame_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_cache_meta_edition
    ON feature_frame_cache_meta(edition_id, config_digest);

CREATE TABLE IF NOT EXISTS renewal_frame_lineage (
    lineage_id TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    wire_version TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    binning_digest TEXT NOT NULL,
    cache_disposition TEXT NOT NULL,
    circuit_state TEXT NOT NULL,
    ood_rejected INTEGER NOT NULL,
    fallback_level TEXT NOT NULL,
    fallback_fields_json TEXT NOT NULL,
    frame_digest TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lineage_policy_edition
    ON renewal_frame_lineage(policy_id, edition_id);

CREATE TABLE IF NOT EXISTS edition_audit_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_circuit_state (
    circuit_key TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    probe_stable_count INTEGER NOT NULL DEFAULT 0,
    tripped_features_json TEXT NOT NULL DEFAULT '[]',
    last_max_psi REAL NOT NULL DEFAULT 0.0,
    state_version INTEGER NOT NULL DEFAULT 0,
    last_transition_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_rolling_observations (
    circuit_key TEXT NOT NULL,
    seq INTEGER NOT NULL,
    feature_name TEXT NOT NULL,
    bin_label TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (circuit_key, seq, feature_name, bin_label)
);

CREATE INDEX IF NOT EXISTS idx_drift_rolling_key_seq
    ON drift_rolling_observations(circuit_key, seq);
"""


def canonical_sha256(payload: Any) -> str:
    """对任意可 JSON 序列化的结构生成确定性 SHA-256 十六进制摘要。"""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """通过同目录临时文件 + fsync + os.replace 原子写入 JSON 文件。"""
    dest = Path(target_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_policy_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """加载核保特征策略配置文件。"""
    if config_path is None:
        env_path = os.environ.get("INSURE_REC_POLICY_PATH")
        if env_path:
            path = Path(env_path)
        else:
            path = Path(__file__).resolve().parents[3] / "configs" / "actuarial_feature_policy.json"
    else:
        path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "editions" not in data:
        raise ValueError(f"核保策略配置缺少 editions 字段: {path}")
    return data


class FeatureWalStore:
    """SQLite WAL 模式连接管理器，供契约版本、缓存与血缘模块复用。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        conn = self.connect()
        try:
            conn.executescript(SCHEMA_DDL)
        finally:
            conn.close()

    @contextlib.contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextlib.contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def journal_mode(self) -> str:
        with self.read_connection() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
