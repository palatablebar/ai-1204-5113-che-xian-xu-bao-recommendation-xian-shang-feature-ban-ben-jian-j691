"""M2 核保特征契约版本注册表公开数据契约与异常定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class EffectiveWindowOverlapError(ValueError):
    """生效时间半开区间 [effective_from, effective_until) 与已有版本重叠冲突。"""

    def __init__(self, edition_id: str, conflicts: list[str]) -> None:
        self.edition_id = edition_id
        self.conflicts = list(conflicts)
        super().__init__(
            f"版本 {edition_id} 生效区间与已有版本重叠: {', '.join(conflicts)}"
        )


class StaleEditionConflictError(RuntimeError):
    """乐观锁版本号过期，拒绝陈旧提交覆盖最新核保特征契约。"""

    def __init__(self, edition_id: str, expected_lock: int, actual_lock: int) -> None:
        self.edition_id = edition_id
        self.expected_lock = expected_lock
        self.actual_lock = actual_lock
        super().__init__(
            f"版本 {edition_id} 乐观锁冲突: 期望 lock_version={expected_lock}, 当前为 {actual_lock}"
        )


class SchemaResolutionError(LookupError):
    """指定时间戳未命中任何已激活的核保特征契约版本。"""


@dataclass(frozen=True)
class AliasMappingRule:
    """跨版本字段重命名与量纲缩放映射规则。"""

    source_field: str
    target_field: str
    scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_field": self.source_field,
            "target_field": self.target_field,
            "scale": self.scale,
        }


@dataclass(frozen=True)
class SchemaEditionSnapshot:
    """核保特征契约版本只读快照，向下游分箱、缓存、兜底与血缘模块传播。"""

    edition_id: str
    contract_family: str
    schema_version: str
    lock_version: int
    effective_from: str
    effective_until: str
    config_digest: str
    field_aliases: dict[str, AliasMappingRule]
    binning_edges: dict[str, tuple[float, ...]]
    standardized_features: tuple[str, ...]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "contract_family": self.contract_family,
            "schema_version": self.schema_version,
            "lock_version": self.lock_version,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "config_digest": self.config_digest,
            "field_aliases": {k: v.to_dict() for k, v in self.field_aliases.items()},
            "binning_edges": {k: list(v) for k, v in self.binning_edges.items()},
            "standardized_features": list(self.standardized_features),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EditionUpgradeResult:
    """契约版本升级回执，携带前后摘要以便下游缓存失效与审计追踪。"""

    edition_id: str
    previous_lock_version: int
    new_lock_version: int
    previous_digest: str
    new_digest: str
    changed_features: tuple[str, ...]
    snapshot: SchemaEditionSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "previous_lock_version": self.previous_lock_version,
            "new_lock_version": self.new_lock_version,
            "previous_digest": self.previous_digest,
            "new_digest": self.new_digest,
            "changed_features": list(self.changed_features),
            "snapshot": self.snapshot.to_dict(),
        }
