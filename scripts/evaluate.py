"""Full-scale evaluation (Q4). Reproducible: fixed seeds, pinned versions.

Usage:  python scripts/evaluate.py [--seeds 0 1 2 3 4] [--out reports/eval]

Writes results.json, groups.csv, errors.csv, errors_examples.csv and charts.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from common import EXPECTED_SHA256, RAW_CSV, ROOT, load_all, split_masks

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from noshow_risk.ai.gbt_scorer import sha256_of  # noqa: E402
from noshow_risk.evaluation import EXTRA, bootstrap_diff, group_table, grouped_cv, temporal_evaluation  # noqa: E402
from noshow_risk.rules.action_policy import Policy  # noqa: E402
from noshow_risk.training import top_k_mask  # noqa: E402


def summarize(values: list[float]) -> dict:
    arr = np.array(values)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=str(ROOT / "reports" / "eval"))
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.out if not args.out.startswith("/") else args.out
    from pathlib import Path

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    data_sha = sha256_of(RAW_CSV)
    frame, feat, valid = load_all()
    policy = Policy(**json.loads((ROOT / "config" / "policy.json").read_text()))
    for col in EXTRA:
        feat[col] = frame[col]
    feat["pid"] = frame["pid"]
    fac_counts = frame["facility_id"].map(frame["facility_id"].value_counts())
    masks = {k: v & valid for k, v in split_masks(frame).items()}
    y = frame["label"]

    info = {
        "dataset": {
            "file": RAW_CSV.name,
            "sha256": data_sha,
            "matches_expected": data_sha == EXPECTED_SHA256,
            "rows": int(len(frame)),
            "invalid_rows_excluded": int((~valid).sum()),
            "no_show_rate": float(y.mean()),
            "patients": int(frame["pid"].nunique()),
            "split_rows": {k: int(v.sum()) for k, v in masks.items()},
            "split_noshows": {k: int(y[v].sum()) for k, v in masks.items()},
            "split_dates": {
                k: [str(frame.loc[v, "event_date"].min().date()), str(frame.loc[v, "event_date"].max().date())]
                for k, v in masks.items()
            },
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "seeds": args.seeds,
        "policy": policy.__dict__,
    }

    # ---- A. temporal holdout, repeated over seeds
    per_seed, first = [], None
    for seed in args.seeds:
        res = temporal_evaluation(feat, y, masks, seed, policy)
        per_seed.append(res["metrics"])
        if first is None:
            first = res
    methods = ["uniform", "rule", "gbt", "logreg", "gbt_extra"]
    metric_names = ["recall_at_20", "precision_at_20", "roc_auc", "pr_auc"]
    temporal = {m: {k: summarize([s[m][k] for s in per_seed]) for k in metric_names} for m in methods}
    for m in ("gbt", "logreg", "gbt_extra"):
        for k in ("brier", "ece"):
            temporal[m][k] = summarize([s[m][k] for s in per_seed])
    temporal["bands_seed0"] = per_seed[0]["bands"]
    temporal["per_seed_recall20"] = {m: [s[m]["recall_at_20"] for s in per_seed] for m in methods}
    yt, sc = first["y"], first["scores"]
    temporal["bootstrap_gbt_minus_rule"] = bootstrap_diff(yt, sc["gbt"], sc["rule"], 1000, 0)
    temporal["bootstrap_rule_minus_uniform"] = bootstrap_diff(yt, sc["rule"], sc["uniform"], 1000, 0)
    info["temporal"] = temporal

    # ---- B. patient-grouped 5-fold CV over all valid rows (larger, more varied test set)
    if not args.skip_cv:
        cv_runs = [grouped_cv(feat[valid], y[valid], frame.loc[valid, "pid"], seed) for seed in args.seeds[:3]]
        info["grouped_cv"] = {
            m: {k: summarize([r["metrics"][m][k] for r in cv_runs]) for k in metric_names}
            for m in ("uniform", "rule", "gbt")
        }
        info["grouped_cv"]["rows_tested"] = int(valid.sum())

    # ---- groups (temporal test, seed 0)
    te = masks["test"]
    test_frame = feat[te].assign(facility_rows_total=fac_counts[te].to_numpy())
    groups = group_table(test_frame.reset_index(drop=True), yt, sc, args.seeds[0])
    groups.to_csv(out / "groups.csv", index=False)

    # ---- error analysis (temporal test, seed 0)
    sel = top_k_mask(sc["gbt"], 0.2, args.seeds[0])
    sel_rule = top_k_mask(sc["rule"], 0.2, args.seeds[0])
    err = test_frame.reset_index(drop=True).assign(
        pc_eid=frame.loc[te, "pc_eid"].to_numpy(),
        label=yt,
        gbt=sc["gbt"],
        rule=sc["rule"],
        selected=sel,
        rule_selected=sel_rule,
    )
    fn, fp = err[(err.label == 1) & ~err.selected], err[(err.label == 0) & err.selected]
    error_types = {
        "false_negatives_total": int(len(fn)),
        "fn_same_day": int((fn.lead_days == 0).sum()),
        "fn_first_visit_short_lead": int(((fn.prior_appts == 0) & fn.lead_days.between(1, 7)).sum()),
        "fn_first_visit_any": int((fn.prior_appts == 0).sum()),
        "fn_missed_before_but_low": int((fn.prior_noshows > 0).sum()),
        "false_positives_total": int(len(fp)),
        "fp_long_lead": int((fp.lead_days >= 31).sum()),
        "fp_missed_before": int((fp.prior_noshows > 0).sum()),
        "fp_age_13_30": int(fp.age.between(13, 30).sum()),
        "caught_by_rule_missed_by_model": int(((err.label == 1) & err.rule_selected & ~err.selected).sum()),
        "caught_by_model_missed_by_rule": int(((err.label == 1) & ~err.rule_selected & err.selected).sum()),
    }
    # calibration in the top decile
    top = err.gbt >= np.quantile(err.gbt, 0.9)
    error_types["top_decile_mean_predicted"] = float(err.gbt[top].mean())
    error_types["top_decile_observed_rate"] = float(err.label[top].mean())
    deciles = pd.qcut(err.gbt.rank(method="first"), 10, labels=False)
    calib = err.groupby(deciles).agg(predicted=("gbt", "mean"), observed=("label", "mean"), n=("label", "size"))
    calib.to_csv(out / "calibration_deciles.csv")
    info["error_analysis"] = error_types
    examples = pd.concat(
        [
            fn[fn.lead_days == 0].sort_values("gbt").head(2).assign(case="FN same-day booking"),
            fn[(fn.prior_appts == 0) & fn.lead_days.between(1, 7)]
            .sort_values("gbt")
            .head(2)
            .assign(case="FN first visit, short lead"),
            fn[(fn.prior_noshows > 0) & (fn.lead_days > 0)]
            .sort_values("gbt")
            .head(1)
            .assign(case="FN missed before, ranked low"),
            fn[fn.prior_appts >= 20].sort_values("gbt").head(1).assign(case="FN very frequent visitor"),
            fp[fp.prior_noshows > 0]
            .sort_values("gbt", ascending=False)
            .head(2)
            .assign(case="FP missed before, attended"),
            fp[fp.lead_days >= 31].sort_values("gbt", ascending=False).head(1).assign(case="FP long lead, attended"),
        ]
    )
    examples = examples.drop_duplicates("pc_eid").drop(columns=["pid"])
    examples.to_csv(out / "error_examples.csv", index=False)

    # ---- latency and memory of batch prediction
    bundle = first["bundle"]
    x_one = feat[te].iloc[:1]
    from noshow_risk.training import predict_bundle

    t = time.perf_counter()
    for _ in range(200):
        predict_bundle(bundle, x_one)
    single_ms = (time.perf_counter() - t) / 200 * 1000
    t = time.perf_counter()
    predict_bundle(bundle, feat[te])
    batch_ms = (time.perf_counter() - t) * 1000
    info["latency"] = {
        "single_row_predict_ms": single_ms,
        "batch_predict_ms_total": batch_ms,
        "batch_rows": int(te.sum()),
        "batch_us_per_row": batch_ms * 1000 / int(te.sum()),
        "model_file_bytes": (ROOT / "models" / "active" / "model.joblib").stat().st_size,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "api_cost": 0.0,
    }
    info["runtime_seconds"] = time.time() - started
    (out / "results.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")

    charts(out, temporal, groups, calib)
    print(json.dumps({k: info[k] for k in ("dataset", "latency")}, indent=1, default=float))
    for m in methods:
        print(m, {k: round(v["mean"], 4) for k, v in temporal[m].items()})
    print("bootstrap", temporal["bootstrap_gbt_minus_rule"])
    if "grouped_cv" in info:
        print("cv", {m: round(info["grouped_cv"][m]["recall_at_20"]["mean"], 4) for m in ("uniform", "rule", "gbt")})
    print(f"done in {info['runtime_seconds']:.1f}s -> {out}")
    return 0


def charts(out, temporal: dict, groups: pd.DataFrame, calib: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    labels = {
        "uniform": "Current (uniform)",
        "rule": "Points rule",
        "gbt": "GBT model",
        "logreg": "Logistic reg.",
        "gbt_extra": "GBT + extra data",
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    names = list(labels)
    vals = [temporal[n]["recall_at_20"]["mean"] * 100 for n in names]
    sds = [temporal[n]["recall_at_20"]["sd"] * 100 for n in names]
    colors = ["#9AA5AB", "#9A6412", "#0E6B66", "#5C8FA8", "#3F7D4E"]
    bars = ax.bar([labels[n] for n in names], vals, yerr=sds, color=colors, capsize=3)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("No-shows reached by calling top 20%")
    ax.set_ylim(0, max(vals) + 10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "recall_at_20.png", dpi=200)
    plt.close(fig)

    g = groups[groups.group != "All"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ypos = np.arange(len(g))
    ax.barh(ypos - 0.2, g.recall20_rule * 100, height=0.4, color="#9A6412", label="Points rule")
    ax.barh(ypos + 0.2, g.recall20_gbt * 100, height=0.4, color="#0E6B66", label="GBT model")
    ax.set_yticks(ypos, [f"{a} (n={n})" for a, n in zip(g.group, g.n, strict=True)], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Share of the group's no-shows inside the top-20% call list (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "groups.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 0.7], [0, 0.7], color="#9AA5AB", lw=1, ls="--")
    ax.plot(calib.predicted, calib.observed, marker="o", color="#0E6B66")
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed no-show rate")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
