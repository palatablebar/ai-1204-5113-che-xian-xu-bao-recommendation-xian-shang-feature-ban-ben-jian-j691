"""基于 Python 3.11 标准库 ThreadingHTTPServer 的续保特征服务 HTTP 诊断与执行 API。"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

from insure_rec_features.actuarial_schema_map.contracts import (
    EffectiveWindowOverlapError,
    SchemaResolutionError,
    StaleEditionConflictError,
)
from insure_rec_features.cli import RenewalFeatureOrchestrator
from insure_rec_features.underwrite_feat_cache.contracts import FeatureGraphCycleError


ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务健康检查与 WAL 状态"},
    {"method": "GET", "path": "/routes", "summary": "返回全部 HTTP 诊断与模块接口清单"},
    {"method": "POST", "path": "/api/wire/parse", "summary": "M1 解析单条/批量续保报文并验拼批不变性"},
    {"method": "POST", "path": "/api/wire/metrics", "summary": "M1 计算空正样本安全排序桶指标"},
    {"method": "GET", "path": "/api/schema/editions", "summary": "M2 查询已注册的核保特征契约版本"},
    {"method": "POST", "path": "/api/schema/upgrade", "summary": "M2 乐观锁升版并触发下游分箱/缓存失效"},
    {"method": "POST", "path": "/api/binning/align", "summary": "M3 跨版本分箱对齐与 Welford 标准化"},
    {"method": "POST", "path": "/api/drift/inspect", "summary": "M4 PSI 分布漂移与 OOD 拒识熔断评估"},
    {"method": "POST", "path": "/api/fallback/resolve", "summary": "M5 检索四级静态群体基线"},
    {"method": "GET", "path": "/api/cache/stats", "summary": "M6 查询配置摘要缓存容量与失效计数"},
    {"method": "POST", "path": "/api/features/materialize", "summary": "端到端 M1-M7 特征帧物化与血缘落账"},
    {"method": "GET", "path": "/api/lineage/report", "summary": "M7 汇总血缘对账报告与升版审计事件"},
)


class RenewalFeatureHttpServer(ThreadingHTTPServer):
    """挂载 RenewalFeatureOrchestrator 的多线程 HTTP 服务器。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        orchestrator: RenewalFeatureOrchestrator,
    ) -> None:
        self.orchestrator = orchestrator
        super().__init__(server_address, RenewalFeatureRequestHandler)


class RenewalFeatureRequestHandler(BaseHTTPRequestHandler):
    """处理 JSON 请求并返回规范状态码。"""

    server: RenewalFeatureHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("INSURE_REC_HTTP_QUIET", "1") == "1":
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("HTTP 请求体必须为 JSON 对象")
        return parsed

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        qs = parse_qs(parsed_url.query)
        orch = self.server.orchestrator

        try:
            if path == "/healthz":
                active = orch.schema_map.resolve_active_edition(
                    orch.contract_family, orch.default_active_ts
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "journal_mode": orch.store.journal_mode(),
                        "active_edition_id": active.edition_id,
                        "active_lock_version": active.lock_version,
                        "active_config_digest": active.config_digest,
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_TABLE)})
                return

            if path == "/api/schema/editions":
                family = qs.get("contract_family", [None])[0]
                editions = [ed.to_dict() for ed in orch.schema_map.list_editions(family)]
                self._send_json(HTTPStatus.OK, {"editions": editions})
                return

            if path == "/api/cache/stats":
                self._send_json(HTTPStatus.OK, orch.feat_cache.get_stats().to_dict())
                return

            if path == "/api/lineage/report":
                policy_id = qs.get("policy_id", [None])[0]
                edition_id = qs.get("edition_id", [None])[0]
                summary = orch.lineage_db.summarize_audit()
                filtered = (
                    [
                        r.to_dict()
                        for r in orch.lineage_db.query_records(
                            policy_id=policy_id, edition_id=edition_id
                        )
                    ]
                    if (policy_id or edition_id)
                    else None
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": summary.to_dict(),
                        "filtered_records": filtered,
                        "audit_events": [e.to_dict() for e in orch.lineage_db.list_audit_events()],
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到路由: {path}"})
        except Exception as exc:
            self._handle_error(exc)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        orch = self.server.orchestrator

        try:
            body = self._read_json_body()

            if path == "/api/wire/parse":
                envelopes = body.get("envelopes")
                if envelopes is None and "envelope" in body:
                    envelopes = [body["envelope"]]
                if not isinstance(envelopes, list):
                    raise ValueError("缺少 envelopes 列表")
                parsed = orch.wire_parser.parse_batch(envelopes)
                inv = orch.wire_parser.verify_batch_invariance(envelopes)
                self._send_json(
                    HTTPStatus.OK,
                    {"parsed": parsed.to_dict(), "batch_invariance": inv},
                )
                return

            if path == "/api/wire/metrics":
                report = orch.wire_parser.evaluate_ranking_bucket(
                    bucket_id=str(body.get("bucket_id", "api_bucket")),
                    scores=body.get("scores", []),
                    labels=body.get("labels", []),
                    k=int(body.get("k", 5)),
                    threshold=float(body.get("threshold", 0.5)),
                )
                self._send_json(HTTPStatus.OK, report.to_dict())
                return

            if path == "/api/schema/upgrade":
                res = orch.upgrade_schema_and_propagate(
                    edition_id=str(body["edition_id"]),
                    expected_lock_version=int(body["expected_lock_version"]),
                    new_binning_edges=body.get("new_binning_edges"),
                    new_field_aliases=body.get("new_field_aliases"),
                    new_effective_until=body.get("new_effective_until"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/binning/align":
                envelopes = body.get("envelopes") or []
                ev_ts = body.get("event_ts") or orch.default_active_ts
                edition = orch.schema_map.resolve_active_edition(orch.contract_family, str(ev_ts))
                artifact = orch.get_or_fit_artifact(edition)
                parsed = orch.wire_parser.parse_batch(envelopes)
                aligned = orch.binning_bridge.align_batch(parsed.records, edition, artifact)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "edition_id": edition.edition_id,
                        "config_digest": edition.config_digest,
                        "binning_digest": artifact.binning_digest,
                        "aligned_frames": [f.to_dict() for f in aligned],
                    },
                )
                return

            if path == "/api/drift/inspect":
                envelopes = body.get("envelopes") or []
                ev_ts = body.get("event_ts") or orch.default_active_ts
                edition = orch.schema_map.resolve_active_edition(orch.contract_family, str(ev_ts))
                artifact = orch.get_or_fit_artifact(edition)
                parsed = orch.wire_parser.parse_batch(envelopes)
                aligned = orch.binning_bridge.align_batch(parsed.records, edition, artifact)
                circuit_eval = orch.evaluate_drift_circuit(aligned, artifact, edition)
                payload = circuit_eval.batch_report.to_dict()
                payload["evaluation_mode"] = circuit_eval.evaluation_mode.value
                payload["effective_sample_count"] = circuit_eval.effective_sample_count
                payload["circuit"] = circuit_eval.circuit.to_dict()
                payload["transition"] = (
                    circuit_eval.transition.to_dict()
                    if circuit_eval.transition is not None
                    else None
                )
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/fallback/resolve":
                level, profile = orch.fallback_bank.lookup_cohort(
                    region_tier=str(body.get("region_tier", "*")),
                    vehicle_class=str(body.get("vehicle_class", "*")),
                    coverage_plan=str(body.get("coverage_plan", "*")),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"fallback_level": level.value, "profile": profile.to_dict()},
                )
                return

            if path == "/api/features/materialize":
                envelopes = body.get("envelopes")
                if envelopes is None and "envelope" in body:
                    envelopes = [body["envelope"]]
                if not isinstance(envelopes, list):
                    raise ValueError("缺少 envelopes 列表")
                res = orch.materialize_envelopes(
                    envelopes,
                    event_ts=body.get("event_ts"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到路由: {path}"})
        except Exception as exc:
            self._handle_error(exc)

    def _handle_error(self, exc: Exception) -> None:
        if isinstance(exc, (EffectiveWindowOverlapError, StaleEditionConflictError)):
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": type(exc).__name__})
        elif isinstance(exc, SchemaResolutionError):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc), "code": type(exc).__name__})
        elif isinstance(exc, (ValueError, KeyError, json.JSONDecodeError, FeatureGraphCycleError)):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": type(exc).__name__})
        else:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": str(exc), "code": type(exc).__name__},
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> RenewalFeatureHttpServer:
    target_db = db_path or os.environ.get("INSURE_REC_DB_PATH")
    if not target_db:
        target_db = Path(tempfile.gettempdir()) / "insure_rec_features_server.db"
    orch = RenewalFeatureOrchestrator(db_path=target_db, policy_path=policy_path)
    return RenewalFeatureHttpServer((host, port), orchestrator=orch)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="启动车险续保推荐特征兼容与兜底 HTTP 服务")
    parser.add_argument("--host", default=os.environ.get("INSURE_REC_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("INSURE_REC_PORT", "8000")),
    )
    parser.add_argument("--db", default=os.environ.get("INSURE_REC_DB_PATH"))
    parser.add_argument("--policy", default=os.environ.get("INSURE_REC_POLICY_PATH"))
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
