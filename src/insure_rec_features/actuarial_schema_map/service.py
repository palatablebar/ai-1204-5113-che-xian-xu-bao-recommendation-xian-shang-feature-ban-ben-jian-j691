"""M2 核保特征契约版本管理公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import (
    EditionUpgradeResult,
    SchemaEditionSnapshot,
)
from insure_rec_features.actuarial_schema_map.edition_registry import (
    ActuarialEditionRegistry,
)
from insure_rec_features.core.feature_wal_db import FeatureWalStore


class ActuarialSchemaMapService:
    """对外提供核保契约版本初始化、区间解析、乐观锁升版及冲突审计能力。"""

    def __init__(self, store: FeatureWalStore) -> None:
        self.store = store
        self._registry = ActuarialEditionRegistry(store)

    def bootstrap_from_policy(self, policy_config: Mapping[str, Any]) -> list[SchemaEditionSnapshot]:
        """幂等加载策略配置中的核保特征契约版本至 SQLite WAL。"""
        family = str(policy_config.get("contract_family", "auto_renewal_ranker"))
        existing_ids = {ed.edition_id for ed in self._registry.list_editions(family)}
        snapshots: list[SchemaEditionSnapshot] = []
        for item in policy_config.get("editions", []):
            ed_id = str(item["edition_id"])
            if ed_id in existing_ids:
                snapshots.append(self._registry.get_by_id(ed_id))
            else:
                snap = self._registry.register_edition(
                    edition_id=ed_id,
                    contract_family=family,
                    schema_version=str(item["schema_version"]),
                    effective_from=str(item["effective_from"]),
                    effective_until=str(item["effective_until"]),
                    field_aliases=item["field_aliases"],
                    binning_edges=item["binning_edges"],
                    standardized_features=item["standardized_features"],
                )
                snapshots.append(snap)
        return snapshots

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
    ) -> SchemaEditionSnapshot:
        return self._registry.register_edition(
            edition_id=edition_id,
            contract_family=contract_family,
            schema_version=schema_version,
            effective_from=effective_from,
            effective_until=effective_until,
            field_aliases=field_aliases,
            binning_edges=binning_edges,
            standardized_features=standardized_features,
        )

    def upgrade_edition(
        self,
        *,
        edition_id: str,
        expected_lock_version: int,
        new_binning_edges: Mapping[str, Sequence[float]] | None = None,
        new_field_aliases: Mapping[str, Mapping[str, Any]] | None = None,
        new_effective_until: str | None = None,
    ) -> EditionUpgradeResult:
        return self._registry.upgrade_edition(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            new_binning_edges=new_binning_edges,
            new_field_aliases=new_field_aliases,
            new_effective_until=new_effective_until,
        )

    def resolve_active_edition(
        self,
        contract_family: str,
        event_ts: str,
    ) -> SchemaEditionSnapshot:
        return self._registry.resolve_at(contract_family, event_ts)

    def get_edition(self, edition_id: str) -> SchemaEditionSnapshot:
        return self._registry.get_by_id(edition_id)

    def list_editions(self, contract_family: str | None = None) -> list[SchemaEditionSnapshot]:
        return self._registry.list_editions(contract_family)
