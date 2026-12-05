"""M5 分层静态群体基线兜底引擎公开服务门面。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.cohort_fallback_bank.cohort_resolver import (
    HierarchicalCohortResolver,
)
from insure_rec_features.cohort_fallback_bank.contracts import (
    CohortBaselineProfile,
    FallbackLevel,
    MaterializedFeatureFrame,
)
from insure_rec_features.drift_circuit_watch.contracts import FrameCircuitVerdict


class CohortFallbackBankService:
    """按车型、险种与地区层级管理静态群体基线并执行缺失/熔断兜底物化。"""

    def __init__(self, profiles: Sequence[CohortBaselineProfile]) -> None:
        self._resolver = HierarchicalCohortResolver(profiles)

    @classmethod
    def from_policy(cls, policy_config: Mapping[str, Any]) -> "CohortFallbackBankService":
        raw_list = policy_config.get("cohort_baselines") or []
        profiles = [CohortBaselineProfile.from_dict(item) for item in raw_list]
        return cls(profiles)

    def lookup_cohort(
        self,
        region_tier: str,
        vehicle_class: str,
        coverage_plan: str,
    ) -> tuple[FallbackLevel, CohortBaselineProfile]:
        return self._resolver.resolve_profile(region_tier, vehicle_class, coverage_plan)

    def apply_fallback(
        self,
        frame: AlignedFeatureFrame,
        verdict: FrameCircuitVerdict,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
    ) -> MaterializedFeatureFrame:
        return self._resolver.materialize_frame(
            frame=frame,
            verdict=verdict,
            edition=edition,
            artifact=artifact,
        )

    def list_cohorts(self) -> list[CohortBaselineProfile]:
        return self._resolver.list_profiles()
