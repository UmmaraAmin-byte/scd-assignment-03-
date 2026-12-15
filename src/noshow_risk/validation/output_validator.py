"""Output validation: checks every AI result before it is stored or shown."""

from __future__ import annotations

import math

from noshow_risk.domain import ScorerOutput

MAX_REASONS = 3
MAX_REASON_TEXT = 255


class InvalidOutput(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def check_output(output: object, pc_eid: int, expected_version: str | None, expected_schema: str) -> ScorerOutput:
    if not isinstance(output, ScorerOutput):
        raise InvalidOutput("wrong_type", f"expected ScorerOutput, got {type(output).__name__}")
    if output.pc_eid != pc_eid:
        raise InvalidOutput("wrong_appointment", f"result is for {output.pc_eid}, not {pc_eid}")
    score = output.score
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise InvalidOutput("score_not_number", f"score {score!r} is not a finite number")
    if not 0.0 <= score <= 1.0:
        raise InvalidOutput("score_out_of_range", f"score {score} is outside [0, 1]")
    if expected_version is not None and output.model_version != expected_version:
        raise InvalidOutput("unknown_model_version", f"{output.model_version!r} is not the approved version")
    if output.feature_schema_version != expected_schema:
        raise InvalidOutput("schema_mismatch", f"schema {output.feature_schema_version!r} != {expected_schema!r}")
    if len(output.reasons) > MAX_REASONS:
        raise InvalidOutput("too_many_reasons", f"{len(output.reasons)} reasons, at most {MAX_REASONS} allowed")
    for reason in output.reasons:
        if reason.effect not in ("raises", "lowers") or len(reason.text) > MAX_REASON_TEXT:
            raise InvalidOutput("bad_reason", f"invalid reason {reason.code!r}")
    return output
