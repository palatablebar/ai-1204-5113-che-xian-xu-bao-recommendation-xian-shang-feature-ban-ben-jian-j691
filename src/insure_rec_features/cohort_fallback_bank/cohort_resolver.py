"""M5 分层静态群体基线回退解析引擎。"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.cohort_fallback_bank.contracts import (
    CohortBaselineProfile,
    FallbackLevel,
    MaterializedFeatureFrame,
)
from insure_rec_features.drift_circuit_watch.contracts import (
    CircuitState,
    FrameCircuitVerdict,
)


def _project_bin(value: float, edges: Sequence[float]) -> str:
    """按当前契约版本的半开分箱切点投影单个数值特征。"""
    if value < edges[0]:
        return "B_UNDERFLOW"
    for idx in range(len(edges) - 1):
        if edges[idx] <= value < edges[idx + 1]:
            return f"B_{idx:02d}"
    return f"B_{len(edges) - 1:02d}_TAIL"


class HierarchicalCohortResolver:
    """按 (地区层级, 车型分类, 险种方案) 四级回退链解析静态核保群体基线。"""

    def __init__(self, profiles: Sequence[CohortBaselineProfile]) -> None:
        self._index: dict[tuple[str, str, str], CohortBaselineProfile] = {}
        for prof in profiles:
            key = (prof.region_tier, prof.vehicle_class, prof.coverage_plan)
            self._index[key] = prof
        if ("*", "*", "*") not in self._index:
            raise ValueError("群体基线库缺少兜底全局基线 (*, *, *)")

    def resolve_profile(
        self,
        region_tier: str,
        vehicle_class: str,
        coverage_plan: str,
    ) -> tuple[FallbackLevel, CohortBaselineProfile]:
        """沿四级优先级依次检索最细粒度的匹配群体基线。"""
        candidates: list[tuple[FallbackLevel, tuple[str, str, str]]] = [
            (FallbackLevel.L1_EXACT_COHORT, (region_tier, vehicle_class, coverage_plan)),
            (FallbackLevel.L2_REGION_VEHICLE, (region_tier, vehicle_class, "*")),
            (FallbackLevel.L3_VEHICLE_CLASS, ("*", vehicle_class, "*")),
            (FallbackLevel.L4_GLOBAL_PRIOR, ("*", "*", "*")),
        ]
        for level, key in candidates:
            found = self._index.get(key)
            if found is not None:
                return level, found
        return FallbackLevel.L4_GLOBAL_PRIOR, self._index[("*", "*", "*")]

    def materialize_frame(
        self,
        frame: AlignedFeatureFrame,
        verdict: FrameCircuitVerdict,
        edition: SchemaEditionSnapshot,
        artifact: BinningArtifact,
    ) -> MaterializedFeatureFrame:
        """结合当前生效契约与熔断判决，补全缺失/超时/OOD/漂移特征并重新投影特征空间。"""
        if frame.edition_id != edition.edition_id or frame.config_digest != edition.config_digest:
            raise ValueError(
                f"特征帧与当前契约版本不一致: frame={frame.edition_id} vs edition={edition.edition_id}"
            )
        if artifact.config_digest != edition.config_digest:
            raise ValueError("分箱制品摘要与生效契约不一致，无法执行兜底重投影")

        need_replace: set[str] = set(frame.missing_fields)
        for flagged in verdict.flagged_features:
            if flagged in edition.standardized_features:
                need_replace.add(flagged)

        # 若整体 L2 距离触发 OOD 拒识，则对全部核心数值特征统一回退至群体静态基线
        full_ood_fallback = any(
            reason.startswith("l2_distance_ood:") for reason in verdict.ood_reasons
        )
        if full_ood_fallback:
            need_replace.update(edition.standardized_features)

        notes: list[str] = []
        if not need_replace and verdict.circuit_state == CircuitState.CLOSED and not verdict.ood_rejected:
            matched_level = FallbackLevel.L0_NONE
            matched_profile = self._index[("*", "*", "*")]
            matched_key = "NONE"
            completed_canonical = {
                feat: float(frame.canonical_values[feat])
                for feat in edition.standardized_features
            }
            completed_bins = dict(frame.bin_indices)
            completed_std = {
                feat: float(frame.standardized_values[feat])
                for feat in edition.standardized_features
            }
            effective_conf = (
                verdict.calibrated_confidence
                if verdict.calibrated_confidence is not None
                else frame.cohort_oof_prior
            )
            notes.append("all_features_observed_circuit_closed")
        else:
            matched_level, matched_profile = self.resolve_profile(
                region_tier=frame.region_tier,
                vehicle_class=frame.vehicle_class,
                coverage_plan=frame.coverage_plan,
            )
            matched_key = matched_profile.cohort_key
            global_prof = self._index[("*", "*", "*")]

            completed_canonical = {}
            for feat in edition.standardized_features:
                if feat in need_replace or frame.canonical_values.get(feat) is None:
                    base_val = matched_profile.values.get(
                        feat, global_prof.values.get(feat, 0.0)
                    )
                    completed_canonical[feat] = round(float(base_val), 8)
                else:
                    completed_canonical[feat] = round(float(frame.canonical_values[feat]), 8)

            # 按当前生效契约的 binning_edges 与 Welford 统计量重新投影
            completed_bins = {}
            for feat, edges in sorted(edition.binning_edges.items()):
                completed_bins[feat] = _project_bin(completed_canonical[feat], edges)

            completed_std = {}
            for feat in edition.standardized_features:
                wstats = artifact.welford_stats[feat]
                val = completed_canonical[feat]
                if wstats.is_constant:
                    completed_std[feat] = 0.0
                else:
                    z_score = (val - wstats.mean) / wstats.std_with_eps
                    if not math.isfinite(z_score):
                        z_score = 0.0
                    completed_std[feat] = round(z_score, 8)

            if verdict.ood_rejected:
                effective_conf = round(matched_profile.renewal_prior, 6)
                notes.append(f"ood_rejected_confidence_clamped_to_cohort_prior:{matched_key}")
            elif verdict.circuit_state == CircuitState.OPEN_FALLBACK:
                effective_conf = round(matched_profile.renewal_prior, 6)
                notes.append(f"circuit_open_fallback_to_cohort:{matched_key}")
            else:
                model_conf = (
                    verdict.calibrated_confidence
                    if verdict.calibrated_confidence is not None
                    else frame.cohort_oof_prior
                )
                # 半开缺失态按缺失字段占比向群体先验保守收缩
                miss_ratio = len(need_replace) / max(1, len(edition.standardized_features))
                blended = (1.0 - miss_ratio) * model_conf + miss_ratio * matched_profile.renewal_prior
                effective_conf = round(blended, 6)
                notes.append(f"partial_fallback_shrinkage:ratio={miss_ratio:.2f}")

        return MaterializedFeatureFrame(
            policy_id=frame.policy_id,
            wire_version=frame.wire_version,
            edition_id=edition.edition_id,
            schema_version=edition.schema_version,
            config_digest=edition.config_digest,
            binning_digest=artifact.binning_digest,
            circuit_state=verdict.circuit_state.value,
            ood_rejected=verdict.ood_rejected,
            fallback_level=matched_level,
            matched_cohort_key=matched_key,
            fallback_fields=tuple(sorted(need_replace)),
            canonical_values=completed_canonical,
            bin_indices=completed_bins,
            standardized_values=completed_std,
            effective_renewal_confidence=effective_conf,
            history_summary=dict(frame.history_summary),
            provenance_notes=tuple(notes),
        )

    def list_profiles(self) -> list[CohortBaselineProfile]:
        return [self._index[k] for k in sorted(self._index)]
