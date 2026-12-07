"""Presentation layer (machine interface): REST API with Flask.

  GET  /api/v1/health   -> status, model version, uptime, memory
  GET  /api/v1/model    -> model card (metrics, threshold, parameters)
  GET  /api/v1/metrics  -> live counters used by the stress-test dashboard
  GET  /api/v1/assessments?limit=20 -> latest anonymised assessments
  POST /api/v1/assess   -> body: patient JSON; query ?explain=false to skip SHAP

Errors never crash the server: bad input -> 400 with one message per field,
non-JSON -> 415, unknown route -> 404, anything unexpected -> 500 with an error id.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid

import psutil
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .service import AssessmentService, to_jsonable
from .validator import ValidationError

log = logging.getLogger("cardioxai.api")


class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests = self.ok = self.client_errors = self.server_errors = 0
        self.latency_sum_ms = 0.0

    def record(self, status: int, ms: float):
        with self.lock:
            self.requests += 1
            self.latency_sum_ms += ms
            if status < 400:
                self.ok += 1
            elif status < 500:
                self.client_errors += 1
            else:
                self.server_errors += 1

    def snapshot(self) -> dict:
        with self.lock:
            n = max(self.requests, 1)
            return {"requests": self.requests, "ok": self.ok, "client_errors": self.client_errors,
                    "server_errors": self.server_errors, "mean_latency_ms": self.latency_sum_ms / n,
                    "uptime_s": time.time() - self.started,
                    "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 2**20}


def create_app(service: AssessmentService | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024          # a patient record is < 1 KB
    svc = service or AssessmentService.from_disk()
    counters = Counters()

    @app.before_request
    def _start():
        request._t0 = time.perf_counter()

    @app.after_request
    def _finish(resp):
        ms = (time.perf_counter() - getattr(request, "_t0", time.perf_counter())) * 1000
        if request.path.startswith("/api/v1/assess"):
            counters.record(resp.status_code, ms)
        resp.headers["X-Response-Time-ms"] = f"{ms:.2f}"
        log.info("%s %s %d %.2fms", request.method, request.path, resp.status_code, ms)
        return resp

    @app.get("/api/v1/health")
    def health():
        snap = counters.snapshot()
        return jsonify(status="ok", model_version=svc.card.get("version"),
                       uptime_s=round(snap["uptime_s"], 1), rss_mb=round(snap["rss_mb"], 1))

    @app.get("/api/v1/model")
    def model_card():
        return jsonify(to_jsonable(svc.card))

    @app.get("/api/v1/metrics")
    def metrics():
        return jsonify(counters.snapshot())

    @app.get("/api/v1/assessments")
    def recent():
        if svc.repository is None:
            return jsonify(items=[])
        limit = min(int(request.args.get("limit", 20)), 200)
        return jsonify(items=svc.repository.recent(limit))

    @app.post("/api/v1/assess")
    def assess():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json"), 415
        record = request.get_json(silent=True)
        if record is None:
            return jsonify(error="Body is not valid JSON"), 400
        explain = request.args.get("explain", "true").lower() != "false"
        try:
            result = svc.assess(record, explain=explain)
        except ValidationError as e:
            return jsonify(error="Invalid patient data", fields=e.errors), 400
        return jsonify(to_jsonable(result))

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(error="Not found"), 404

    @app.errorhandler(405)
    def not_allowed(_):
        return jsonify(error="Method not allowed"), 405

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Request body too large"), 413

    @app.errorhandler(Exception)
    def unexpected(e):
        if isinstance(e, HTTPException):
            return jsonify(error=e.description), e.code
        err_id = uuid.uuid4().hex[:8]
        log.exception("unhandled error %s", err_id)
        return jsonify(error="Internal error", error_id=err_id), 500

    return app
