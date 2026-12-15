"""Minimal local model service (Assignment 2: 'a local model service').

Serves any RiskScorer over HTTP on localhost. The API key is read from the
environment variable NOSHOW_SERVER_API_KEY by the caller; it is never logged.
Run:  python -m noshow_risk.ai.model_server  (see README)
"""

from __future__ import annotations

import hmac
import json
import os
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from noshow_risk.ai.interface import RiskScorer
from noshow_risk.domain import FeatureVector


def make_server(scorer: RiskScorer, api_key: str, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep request lines (and headers) out of stderr
            return

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):  # noqa: N802 - http.server naming
            if not hmac.compare_digest(self.headers.get("X-API-Key", ""), api_key):
                return self._send(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                fv = FeatureVector(pc_eid=int(payload["pc_eid"]), values=payload["features"])
                out = scorer.score(fv)
            except (ValueError, KeyError, TypeError):
                return self._send(400, {"error": "bad request"})
            body = asdict(out)
            body["reasons"] = [asdict(r) for r in out.reasons]
            return self._send(200, body)

    return ThreadingHTTPServer((host, port), Handler)


def serve_in_thread(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


if __name__ == "__main__":  # pragma: no cover - manual start
    from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
    from noshow_risk.config import get_settings

    settings = get_settings()
    key = os.environ.get("NOSHOW_SERVER_API_KEY", "")
    if not key:
        raise SystemExit("Set NOSHOW_SERVER_API_KEY in the environment or .env first.")
    srv = make_server(GradientBoostedScorer(Path(settings.model_dir)), key, port=8765)
    print("model service on http://127.0.0.1:8765/score")
    srv.serve_forever()
