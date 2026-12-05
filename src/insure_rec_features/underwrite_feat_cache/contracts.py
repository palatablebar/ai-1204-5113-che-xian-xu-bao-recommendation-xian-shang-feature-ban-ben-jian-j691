"""M6 特征帧缓存控制公开数据契约与图环异常定义。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class FeatureGraphCycleError(ValueError):
    """特征派生计算图存在循环依赖，禁止进入缓存与物化链路。"""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = list(cycle_path)
        super().__init__(f"特征计算图存在环依赖: {' -> '.join(cycle_path)}")


class CacheDisposition(str, Enum):
    """单次特征帧查询与构建的缓存处置结论。"""

    HIT = "HIT"
    MISS_BUILT = "MISS_BUILT"
    INVALIDATED_REBUILT = "INVALIDATED_REBUILT"


@dataclass(frozen=True)
class CacheLookupResult:
    """缓存检索/重建回执，供 M7 血缘台账记录命中与失效原因。"""

    cache_key: str
    policy_id: str
    edition_id: str
    config_digest: str
    binning_digest: str
    disposition: CacheDisposition
    invalidated_previous_keys: tuple[str, ...]
    frame_payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "policy_id": self.policy_id,
            "edition_id": self.edition_id,
            "config_digest": self.config_digest,
            "binning_digest": self.binning_digest,
            "disposition": self.disposition.value,
            "invalidated_previous_keys": list(self.invalidated_previous_keys),
            "frame_payload": dict(self.frame_payload),
        }


@dataclass(frozen=True)
class CacheStatsSnapshot:
    """缓存当前容量、命中率与失效统计快照。"""

    memory_entries: int
    wal_entries: int
    hits: int
    misses: int
    stale_invalidations: int
    max_entries: int

    def to_dict(self) -> dict[str, Any]:
        total = self.hits + self.misses + self.stale_invalidations
        hit_rate = round(self.hits / total, 6) if total > 0 else 0.0
        return {
            "memory_entries": self.memory_entries,
            "wal_entries": self.wal_entries,
            "hits": self.hits,
            "misses": self.misses,
            "stale_invalidations": self.stale_invalidations,
            "max_entries": self.max_entries,
            "hit_rate": hit_rate,
        }
