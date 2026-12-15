"""Adapter for a model served over HTTP (provider 'http').

Used for the local model service of Assignment 2 and to show that the
provider can be swapped by configuration. Privacy guard (requirement AI-01):
only derived feature values are sent, never names or contact details, and
calls to a non-local host are blocked unless NOSHOW_ALLOW_EXTERNAL is true.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from noshow_risk.ai.interface import (
    MalformedResponse,
    PrivacyBlocked,
    RiskScorer,
    ScorerAuthError,
    ScorerUnavailable,
)
from noshow_risk.domain import FEATURE_NAMES, FeatureVector, Reason, ScorerOutput

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
FORBIDDEN_KEYS = frozenset({"fname", "lname", "name", "phone", "phone_cell", "email", "dob", "DOB", "pid", "address"})


def build_payload(features: FeatureVector) -> dict:
    payload = {
        "pc_eid": features.pc_eid,
        "schema": features.schema_version,
        "features": {name: features.values.get(name) for name in FEATURE_NAMES},
    }
    leaked = FORBIDDEN_KEYS.intersection(payload["features"]) | FORBIDDEN_KEYS.intersection(payload)
    if leaked:
        raise PrivacyBlocked(f"payload contains personal fields: {sorted(leaked)}")
    return payload


class HttpModelScorer(RiskScorer):
    name = "http"

    def __init__(self, url: str, api_key: str, timeout_s: float, allow_external: bool = False):
        host = urlparse(url).hostname or ""
        if host not in LOCAL_HOSTS and not allow_external:
            raise PrivacyBlocked(f"external model host '{host}' is not allowed (AI-01)")
        self._url = url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._version = "unknown"

    @property
    def model_version(self) -> str:
        return self._version

    def score(self, features: FeatureVector) -> ScorerOutput:
        body = json.dumps(build_payload(features)).encode("utf-8")
        request = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "X-API-Key": self._api_key},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise ScorerAuthError(f"model service refused credentials (HTTP {exc.code})") from None
            raise ScorerUnavailable(f"model service returned HTTP {exc.code}") from None
        except (TimeoutError, urllib.error.URLError, ConnectionError) as exc:
            raise ScorerUnavailable(f"model service unreachable: {type(exc).__name__}") from None
        return self._parse(raw, features.pc_eid)

    def _parse(self, raw: bytes, pc_eid: int) -> ScorerOutput:
        try:
            data = json.loads(raw.decode("utf-8"))
            self._version = str(data["model_version"])
            return ScorerOutput(
                pc_eid=int(data["pc_eid"]),
                score=float(data["score"]),
                model_version=self._version,
                feature_schema_version=str(data["feature_schema_version"]),
                reasons=tuple(Reason(**r) for r in data.get("reasons", [])),
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise MalformedResponse(f"cannot parse model response for {pc_eid}: {type(exc).__name__}") from None
