"""车险续保推荐特征引擎统一编排器与命令行入口（CLI）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

from insure_rec_features.actuarial_schema_map.contracts import SchemaEditionSnapshot
from insure_rec_features.actuarial_schema_map.service import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge.contracts import BinningArtifact
from insure_rec_features.binning_compat_bridge.service import BinningCompatBridgeService
from insure_rec_features.cohort_fallback_bank.service import CohortFallbackBankService
from insure_rec_features.core.feature_wal_db import (
    FeatureWalStore,
    canonical_sha256,
    load_policy_config,
)
from insure_rec_features.drift_circuit_watch.contracts import (
    CalibrationSummary,
    PersistentCircuitReport,
)
from insure_rec_features.drift_circuit_watch.service import DriftCircuitWatchService
from insure_rec_features.policy_wire_parser.service import PolicyWireParserService
from insure_rec_features.renewal_lineage_db.service import RenewalLineageDbService
from insure_rec_features.underwrite_feat_cache.service import UnderwriteFeatCacheService


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"JSON 根节点必须为对象: {path}")
    return data


class RenewalFeatureOrchestrator:
    """跨模块状态与版本传播编排器：串联 M1 至 M7 完成实时续保特征物化与升版失效。"""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path | None = None,
        training_dataset_path: str | Path | None = None,
    ) -> None:
        self.policy_config = load_policy_config(policy_path)
        self.contract_family = str(
            self.policy_config.get("contract_family", "auto_renewal_ranker")
        )
        self.default_active_ts = str(
            self.policy_config.get("active_timestamp_utc", "2026-06-15T08:00:00Z")
        )
        self.welford_eps = float(self.policy_config.get("welford_eps", 1e-8))
        self.oof_smoothing = float(self.policy_config.get("oof_smoothing_prior", 10.0))

        self.store = FeatureWalStore(db_path)
        self.wire_parser = PolicyWireParserService()
        self.schema_map = ActuarialSchemaMapService(self.store)
        self.binning_bridge = BinningCompatBridgeService()
        self.drift_watch = DriftCircuitWatchService.from_policy(
            self.policy_config, store=self.store
        )
        self.fallback_bank = CohortFallbackBankService.from_policy(self.policy_config)
        cache_cap = int((self.policy_config.get("cache_policy") or {}).get("max_entries", 512))
        self.feat_cache = UnderwriteFeatCacheService(self.store, max_entries=cache_cap)
        self.lineage_db = RenewalLineageDbService(self.store)

        self.schema_map.bootstrap_from_policy(self.policy_config)

        train_path = (
            Path(training_dataset_path)
            if training_dataset_path is not None
            else default_project_root() / "sample_data" / "renewal_realtime_normal.json"
        )
        train_data = load_json_file(train_path)
        self.historical_rows: list[dict[str, Any]] = list(
            train_data.get("historical_training_folds") or []
        )
        self.train_cutoff_utc = str(
            train_data.get("train_cutoff_utc", "2026-04-01T00:00:00Z")
        )

        # 使用历史折 logits/labels 拟合确定性温度缩放校准器
        cal_logits = [float(r["raw_logit"]) for r in self.historical_rows if "raw_logit" in r]
        cal_labels = [int(r["renewed_label"]) for r in self.historical_rows if "raw_logit" in r]
        self.calibration: CalibrationSummary = self.drift_watch.calibrate_temperature(
            cal_logits, cal_labels
        )

        self._artifact_cache: dict[tuple[str, str], BinningArtifact] = {}

    def get_or_fit_artifact(self, edition: SchemaEditionSnapshot) -> BinningArtifact:
        """按 (edition_id, config_digest) 获取或重新拟合历史折分箱与 Welford 制品。"""
        cache_key = (edition.edition_id, edition.config_digest)
        existing = self._artifact_cache.get(cache_key)
        if existing is not None:
            return existing
        artifact = self.binning_bridge.fit_historical(
            edition=edition,
            historical_rows=self.historical_rows,
            train_cutoff_utc=self.train_cutoff_utc,
            oof_smoothing_prior=self.oof_smoothing,
            welford_eps=self.welford_eps,
        )
        self._artifact_cache[cache_key] = artifact
        return artifact

    def circuit_key_for(self, edition: SchemaEditionSnapshot) -> str:
        """持久化熔断器键：绑定契约版本与配置摘要，升版后自动启用全新熔断域。"""
        return f"{edition.edition_id}:{edition.config_digest[:16]}"

    def evaluate_drift_circuit(
        self,
        aligned_frames: Sequence[Any],
        artifact: BinningArtifact,
        edition: SchemaEditionSnapshot,
    ) -> PersistentCircuitReport:
        """经持久化滚动窗熔断状态机评估批次漂移（小批噪声免疫、状态可恢复）。"""
        return self.drift_watch.inspect_batch_persistent(
            aligned_frames,
            artifact,
            circuit_key=self.circuit_key_for(edition),
            temperature=self.calibration.temperature,
        )

    def materialize_envelopes(
        self,
        envelopes: Sequence[Mapping[str, Any]],
        *,
        event_ts: str | None = None,
        report_out: str | Path | None = None,
    ) -> dict[str, Any]:
        """执行端到端 M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 续保特征物化流水线。"""
        active_ts = event_ts or (
            str(envelopes[0].get("event_ts", self.default_active_ts))
            if envelopes
            else self.default_active_ts
        )
        edition = self.schema_map.resolve_active_edition(self.contract_family, active_ts)
        artifact = self.get_or_fit_artifact(edition)

        batch_parsed = self.wire_parser.parse_batch(envelopes)
        invariance = self.wire_parser.verify_batch_invariance(envelopes)
        aligned_frames = self.binning_bridge.align_batch(
            batch_parsed.records, edition, artifact
        )
        circuit_eval = self.evaluate_drift_circuit(aligned_frames, artifact, edition)
        drift_report = circuit_eval.batch_report

        materialized_outputs: list[dict[str, Any]] = []
        lineage_ids: list[str] = []
        for aligned in aligned_frames:
            verdict = drift_report.frame_verdicts[aligned.policy_id]
            input_digest = canonical_sha256(
                {
                    "aligned": aligned.to_dict(),
                    "verdict": verdict.to_dict(),
                }
            )

            def _build_frame(
                _aligned=aligned,
                _verdict=verdict,
                _edition=edition,
                _artifact=artifact,
            ):
                return self.fallback_bank.apply_fallback(
                    frame=_aligned,
                    verdict=_verdict,
                    edition=_edition,
                    artifact=_artifact,
                )

            cache_res = self.feat_cache.fetch_or_materialize(
                policy_id=aligned.policy_id,
                edition=edition,
                artifact=artifact,
                input_digest=input_digest,
                builder=_build_frame,
            )
            lineage_rec = self.lineage_db.record_materialization(cache_res)
            lineage_ids.append(lineage_rec.lineage_id)
            materialized_outputs.append(
                {
                    "policy_id": aligned.policy_id,
                    "cache_disposition": cache_res.disposition.value,
                    "lineage_id": lineage_rec.lineage_id,
                    "frame": cache_res.frame_payload,
                }
            )

        audit_summary = self.lineage_db.summarize_audit()
        written_report_path: str | None = None
        if report_out is not None:
            out_path, _ = self.lineage_db.write_atomic_audit_report(report_out)
            written_report_path = str(out_path)

        return {
            "edition": edition.to_dict(),
            "binning_digest": artifact.binning_digest,
            "calibration": self.calibration.to_dict(),
            "batch_invariance": invariance,
            "drift_report": drift_report.to_dict(),
            "circuit_watch": {
                "evaluation_mode": circuit_eval.evaluation_mode.value,
                "effective_sample_count": circuit_eval.effective_sample_count,
                "window_batch_count": circuit_eval.window_batch_count,
                "circuit": circuit_eval.circuit.to_dict(),
                "transition": (
                    circuit_eval.transition.to_dict()
                    if circuit_eval.transition is not None
                    else None
                ),
            },
            "materialized_frames": materialized_outputs,
            "cache_stats": self.feat_cache.get_stats().to_dict(),
            "lineage_summary": audit_summary.to_dict(),
            "report_path": written_report_path,
        }

    def upgrade_schema_and_propagate(
        self,
        *,
        edition_id: str,
        expected_lock_version: int,
        new_binning_edges: Mapping[str, Sequence[float]] | None = None,
        new_field_aliases: Mapping[str, Mapping[str, Any]] | None = None,
        new_effective_until: str | None = None,
    ) -> dict[str, Any]:
        """在 SQLite WAL 中提交契约升版并向 M3 分箱、M6 缓存与 M7 血缘传播新摘要。"""
        upgrade = self.schema_map.upgrade_edition(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            new_binning_edges=new_binning_edges,
            new_field_aliases=new_field_aliases,
            new_effective_until=new_effective_until,
        )
        new_artifact = self.get_or_fit_artifact(upgrade.snapshot)
        evicted = self.feat_cache.invalidate_on_edition_upgrade(
            edition_id=upgrade.edition_id,
            active_config_digest=upgrade.new_digest,
        )
        audit_evt = self.lineage_db.record_edition_upgrade(
            upgrade=upgrade,
            evicted_cache_entries=evicted,
        )
        return {
            "upgrade": upgrade.to_dict(),
            "new_binning_digest": new_artifact.binning_digest,
            "evicted_cache_entries": evicted,
            "audit_event": audit_evt.to_dict(),
        }


def run_demo_scenario(db_path: str | Path | None = None) -> dict[str, Any]:
    """运行正常 v1/v2 混合续保报文演练，验证缓存命中与契约升版失效传播。"""
    sample_file = default_project_root() / "sample_data" / "renewal_realtime_normal.json"
    dataset = load_json_file(sample_file)
    envelopes = dataset["live_envelopes"]

    if db_path is not None:
        orch = RenewalFeatureOrchestrator(db_path=db_path)
        first_pass = orch.materialize_envelopes(envelopes)
        second_pass = orch.materialize_envelopes(envelopes)
        return {
            "mode": "demo",
            "first_pass": first_pass,
            "second_pass_cache_stats": second_pass["cache_stats"],
            "second_pass_dispositions": [
                item["cache_disposition"] for item in second_pass["materialized_frames"]
            ],
        }

    with tempfile.TemporaryDirectory(prefix="insure_rec_demo_") as tmpdir:
        orch = RenewalFeatureOrchestrator(db_path=Path(tmpdir) / "demo_wal.db")
        first_pass = orch.materialize_envelopes(envelopes)
        second_pass = orch.materialize_envelopes(envelopes)
        return {
            "mode": "demo",
            "first_pass": first_pass,
            "second_pass_cache_stats": second_pass["cache_stats"],
            "second_pass_dispositions": [
                item["cache_disposition"] for item in second_pass["materialized_frames"]
            ],
        }


def run_degraded_scenario(db_path: str | Path | None = None) -> dict[str, Any]:
    """运行缺失哨兵、超时缺失、极端 OOD、全负排序桶与零方差切片降级演练。"""
    degraded_file = default_project_root() / "sample_data" / "renewal_degraded_anomalies.json"
    dataset = load_json_file(degraded_file)
    envelopes = dataset["live_envelopes"]
    bucket = dataset["empty_positive_eval_bucket"]
    const_slice = dataset["constant_variance_slice"]

    def _execute(target_db: Path) -> dict[str, Any]:
        orch = RenewalFeatureOrchestrator(db_path=target_db)
        mat = orch.materialize_envelopes(envelopes)
        ranking_report = orch.wire_parser.evaluate_ranking_bucket(
            bucket_id=str(bucket["bucket_id"]),
            scores=bucket["scores"],
            labels=bucket["labels"],
        )
        welford_zero_var = orch.binning_bridge.welford_summary(
            "insured_amount_cny", const_slice, eps=orch.welford_eps
        )
        return {
            "mode": "degraded",
            "materialization": mat,
            "empty_positive_ranking_report": ranking_report.to_dict(),
            "zero_variance_welford_check": welford_zero_var.to_dict(),
        }

    if db_path is not None:
        return _execute(Path(db_path))

    with tempfile.TemporaryDirectory(prefix="insure_rec_degraded_") as tmpdir:
        return _execute(Path(tmpdir) / "degraded_wal.db")


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="insure-rec-features",
        description="车险续保推荐线上特征版本兼容与缺失降级兜底命令行工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="运行正常 v1/v2 混合报文特征物化与缓存命中演示")
    p_demo.add_argument("--db", default=None, help="可选 SQLite WAL 数据库路径")

    p_deg = sub.add_parser("degraded", help="运行缺失、超时、OOD 与全负样本降级兜底演示")
    p_deg.add_argument("--db", default=None, help="可选 SQLite WAL 数据库路径")

    p_mat = sub.add_parser("materialize", help="读取 JSON 报文文件并执行端到端特征物化")
    p_mat.add_argument("--input", required=True, help="输入续保报文 JSON 文件路径")
    p_mat.add_argument("--db", required=True, help="SQLite WAL 数据库路径")
    p_mat.add_argument("--policy", default=None, help="核保策略 JSON 配置文件路径")
    p_mat.add_argument("--report-out", default=None, help="可选原子血缘审计 JSON 报告输出路径")

    p_up = sub.add_parser("upgrade-schema", help="基于乐观锁升级核保契约分箱边界并清退旧缓存")
    p_up.add_argument("--db", required=True, help="SQLite WAL 数据库路径")
    p_up.add_argument("--edition-id", required=True, help="待升级的契约版本标识，如 ed_v2_2026")
    p_up.add_argument("--expected-lock", required=True, type=int, help="当前乐观锁版本号")
    p_up.add_argument("--feature", required=True, help="待调整分箱的特征名，如 vehicle_age_years")
    p_up.add_argument("--edges", required=True, help="逗号分隔的严格递增切点，如 0,2,4,8,15")
    p_up.add_argument("--policy", default=None, help="核保策略 JSON 配置文件路径")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        result = run_demo_scenario(db_path=args.db)
    elif args.command == "degraded":
        result = run_degraded_scenario(db_path=args.db)
    elif args.command == "materialize":
        raw = load_json_file(args.input)
        envelopes = raw.get("live_envelopes") if "live_envelopes" in raw else raw.get("envelopes", [])
        orch = RenewalFeatureOrchestrator(db_path=args.db, policy_path=args.policy)
        result = orch.materialize_envelopes(envelopes, report_out=args.report_out)
    elif args.command == "upgrade-schema":
        edge_values = [float(x.strip()) for x in args.edges.split(",") if x.strip()]
        orch = RenewalFeatureOrchestrator(db_path=args.db, policy_path=args.policy)
        result = orch.upgrade_schema_and_propagate(
            edition_id=args.edition_id,
            expected_lock_version=args.expected_lock,
            new_binning_edges={args.feature: edge_values},
        )
    else:
        parser.error(f"未知子命令: {args.command}")
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
