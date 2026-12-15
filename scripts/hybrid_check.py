"""Measures one predefined hybrid call-list ordering (Q4d): appointments the rule
marks High (>= 5 points) first, then everything else by model score.
Fixed before looking at the test set; reported on validation and test."""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np

from common import ROOT, load_all, split_masks
from noshow_risk.training import precision_at, predict_bundle, recall_at, rule_points


def main() -> int:
    frame, feat, valid = load_all()
    masks = {k: v & valid for k, v in split_masks(frame).items()}
    bundle = joblib.load(ROOT / "models" / "active" / "model.joblib")
    out = {}
    for split in ("val", "test"):
        m = masks[split]
        y = frame.loc[m, "label"].to_numpy()
        p = predict_bundle(bundle, feat[m])
        pts = rule_points(feat[m])
        hybrid = np.where(pts >= 5, 1.0 + p, p)  # rule-High first, model order inside each group
        out[split] = {
            name: {"recall_at_20": recall_at(y, s), "precision_at_20": precision_at(y, s)}
            for name, s in (("rule", pts.astype(float)), ("gbt", p), ("hybrid", hybrid))
        }
        out[split]["rule_high_share"] = float((pts >= 5).mean())
    (ROOT / "reports" / "eval" / "hybrid.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
