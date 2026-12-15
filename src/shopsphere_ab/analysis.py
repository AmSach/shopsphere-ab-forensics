"""Clean, readable A/B analysis checks for ShopSphere Nginx logs."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from shopsphere_ab.parser import (
    DEFAULT_CONTROL_LOG,
    DEFAULT_TREATMENT_LOG,
    PROJECT_ROOT,
    ExperimentDatasets,
    load_experiment_datasets,
)


def wilson_ci(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Safe 95% proportion interval that works even when successes == 0."""
    # Exact formula:
    # Let p = k / n and z = 1.96 (z^2 = 3.84)
    # center = (p + z^2 / (2 * n)) / (1 + z^2 / n)
    # margin = z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n) / (1 + z^2 / n)
    # Range = [center - margin, center + margin] (gives 0.0% to 43.45% for 0/5, instead of fake 0% to 0%).
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1.0 + (z ** 2) / trials
    center = (p + (z ** 2) / (2.0 * trials)) / denom
    margin = z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * trials)) / trials) / denom
    return (max(0.0, float(center - margin)), min(1.0, float(center + margin)))


def check_baseline(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Assignment baseline: counts, zero crossover, Mobile Safari vs Other, Fisher test."""
    ctrl_ids = set(datasets.control_clicks["visitor_id"])
    treat_ids = set(datasets.treatment_clicks["visitor_id"])
    tv = datasets.treatment_visitors

    summary = tv.groupby("visitor_group")["is_buy_now"].agg(
        visitors="count", buy_now_visitors="sum", rate="mean"
    )
    # Exact formulas (Buy Now Share & Lift):
    # Rate (%) = (Buy Now visitors / Total visitors in group) * 100 -> 20 / 134 = 14.93% vs 190 / 4,066 = 4.67%
    # Diff (pp) = 14.93 - 4.67 = +10.25 pp
    # Relative Rate = 14.93 / 4.67 = 3.19x
    safari_rate = float(summary.loc["Mobile Safari", "rate"])
    other_rate = float(summary.loc["Other visitors", "rate"])

    # Assignment Steps 10-11: Verify device balance (4,000 mobile / 1,000 desktop) & browser mix (%) across clicks.
    clicks = datasets.combined_clicks
    dev_ct = pd.crosstab(clicks["variant"], clicks["device"])
    browser_ct = (pd.crosstab([clicks["variant"], clicks["device"]], clicks["browser"], normalize="index") * 100.0).round(1)

    # Fisher Odds Ratio:
    # OR = (Safari_Buy * Other_Cart) / (Safari_Cart * Other_Buy) = (20 * 3,876) / (114 * 190) = 3.579
    table = pd.crosstab(tv["visitor_group"], tv["cta"]).loc[
        ["Mobile Safari", "Other visitors"], ["buy_now", "add_to_cart"]
    ]
    odds_ratio, p_value = fisher_exact(table.to_numpy())

    return {
        "control_rows": int(len(datasets.control_clicks)),
        "treatment_rows": int(len(datasets.treatment_clicks)),
        "control_unique_visitors": len(ctrl_ids),
        "treatment_unique_visitors": len(treat_ids),
        "crossover_visitors": len(ctrl_ids & treat_ids),
        "device_balance": {var: {dev: int(cnt) for dev, cnt in row.items()} for var, row in dev_ct.iterrows()},
        "browser_mix_pct": {
            f"{idx[0]}|{idx[1]}": {br: float(pct) for br, pct in row.items()}
            for idx, row in browser_ct.iterrows()
        },
        "overall_buy_now_percent": round(float(tv["is_buy_now"].mean() * 100.0), 2),
        "mobile_safari_percent": round(safari_rate * 100.0, 2),
        "other_percent": round(other_rate * 100.0, 2),
        "percentage_point_diff": round((safari_rate - other_rate) * 100.0, 2),
        "relative_rate": round(safari_rate / other_rate, 2),
        "fisher_odds_ratio": round(float(odds_ratio), 3),
        "fisher_p_value": float(p_value),
    }


def check_repeats_and_ios(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Check repeat-click behavior, same-phone iPhone Safari vs Chrome, and Windows drag."""
    # Step 1: Audit repeat clickers in treatment.
    tc = datasets.treatment_clicks.sort_values(["visitor_id", "timestamp"])
    counts = tc["visitor_id"].value_counts()
    repeats = tc[tc["visitor_id"].isin(counts[counts > 1].index)]
    repeat_summary = repeats.groupby("visitor_id")["cta"].nunique()

    # Step 2: Same-phone check (only iOS mobile users: Safari vs Chrome).
    tv = datasets.treatment_visitors
    ios = tv[(tv["operating_system"] == "iOS") & (tv["device"] == "mobile")]
    ios_ct = pd.crosstab(ios["browser"], ios["cta"]).loc[["safari", "chrome"], ["buy_now", "add_to_cart"]]
    ios_or, ios_p = fisher_exact(ios_ct.to_numpy())
    ios_safari_pct = float(ios.loc[ios["browser"] == "safari", "is_buy_now"].mean() * 100.0)
    ios_chrome_pct = float(ios.loc[ios["browser"] == "chrome", "is_buy_now"].mean() * 100.0)

    # Step 3: Segment breakdown with Wilson 95% CIs.
    segments = []
    for (os_name, device_name, browser_name), grp in tv.groupby(["operating_system", "device", "browser"]):
        n = int(len(grp))
        k = int(grp["is_buy_now"].sum())
        lo, hi = wilson_ci(k, n)
        segments.append(
            {
                "operating_system": os_name,
                "device": device_name,
                "browser": browser_name,
                "visitors": n,
                "buy_now": k,
                "rate_pct": round((k / n) * 100.0, 2),
                "wilson_low_pct": round(lo * 100.0, 2),
                "wilson_high_pct": round(hi * 100.0, 2),
            }
        )

    return {
        "repeat_visitors": int(len(repeat_summary)),
        "repeat_visitors_who_switched_cta": int((repeat_summary > 1).sum()),
        "ios_safari_percent": round(ios_safari_pct, 2),
        "ios_chrome_percent": round(ios_chrome_pct, 2),
        "ios_fisher_odds_ratio": round(float(ios_or), 3),
        "ios_fisher_p_value": float(ios_p),
        "segments": segments,
    }


def check_server_speed(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Compare coarse variant guardrails (Step 20) plus hidden latency per button endpoint."""
    clicks = datasets.combined_clicks
    # Step 20 baseline guardrail: coarse variant-level HTTP 2xx success % + median/p95 seconds.
    by_variant = clicks.groupby("variant").agg(
        requests=("request_id", "count"),
        success_percent=("is_http_success", lambda s: round(float(s.mean() * 100.0), 2)),
        median_s=("request_time", "median"),
        p95_s=("request_time", lambda s: s.quantile(0.95)),
    )

    by_button = clicks.groupby(["variant", "cta"])["request_time"].agg(
        requests="count",
        median_s="median",
        p95_s=lambda s: s.quantile(0.95),
        slow_gt_500ms=lambda s: int((s > 0.5).sum()),
    )

    treat_atc = datasets.treatment_clicks.loc[datasets.treatment_clicks["cta"] == "add_to_cart", "request_time"]
    treat_bn = datasets.treatment_clicks.loc[datasets.treatment_clicks["cta"] == "buy_now", "request_time"]
    # Exact formulas (Server Slowdown & Tail Spikes):
    # Median Ratio = median(Buy Now rt) / median(Add to Cart rt) = 0.149s / 0.077s = 1.94x
    # Slow Spike Count = sum(request_time > 0.5s) (106 Treatment vs 53 Control)
    _, mwu_p = mannwhitneyu(treat_bn, treat_atc, alternative="two-sided")

    return {
        "overall_variant_guardrails": {
            var: {k: (int(v) if k == "requests" else round(float(v), 3)) for k, v in row.items()}
            for var, row in by_variant.iterrows()
        },
        "endpoint_latency": {
            f"{idx[0]}|{idx[1]}": {k: (int(v) if k in {"requests", "slow_gt_500ms"} else round(float(v), 4)) for k, v in row.items()}
            for idx, row in by_button.iterrows()
        },
        "buy_now_vs_atc_median_ratio": round(float(treat_bn.median() / treat_atc.median()), 2),
        "buy_now_vs_atc_mwu_p": float(mwu_p),
        "control_slow_gt_500ms": int((datasets.control_clicks["request_time"] > 0.5).sum()),
        "treatment_slow_gt_500ms": int((datasets.treatment_clicks["request_time"] > 0.5).sum()),
    }


def check_bayesian_and_shrinkage(datasets: ExperimentDatasets, seed: int = 42) -> dict[str, Any]:
    """Compute direct probability P(Safari > Other) and pull tiny groups toward 5% average."""
    rng = np.random.default_rng(seed)
    tv = datasets.treatment_visitors

    s_k = int(tv.loc[tv["is_mobile_safari"], "is_buy_now"].sum())
    s_n = int(tv["is_mobile_safari"].sum())
    o_k = int(tv.loc[~tv["is_mobile_safari"], "is_buy_now"].sum())
    o_n = int((~tv["is_mobile_safari"]).sum())

    s_draws = rng.beta(1 + s_k, 1 + s_n - s_k, size=100_000)
    o_draws = rng.beta(1 + o_k, 1 + o_n - o_k, size=100_000)
    diff_pp = (s_draws - o_draws) * 100.0

    # Exact formula (Small-Group Adjustment / Shrinkage):
    # Mixes every browser bucket (k clicks out of n) with 40 imaginary visitors at the overall 5% average (alpha_0 = 0.05 * 40 = 2, total +40):
    # Adjusted Rate = (2 + k) / (40 + n) -> pulls 0/5 safely to (2 + 0) / (40 + 5) = 4.44%, while mobile | chrome (n=2,961) barely moves.
    global_rate = float(tv["is_buy_now"].mean())
    alpha_0, beta_0 = global_rate * 40.0, (1.0 - global_rate) * 40.0
    shrunk = []
    for (dev, br), grp in tv.groupby(["device", "browser"]):
        n, k = int(len(grp)), int(grp["is_buy_now"].sum())
        mean_shrunk = (alpha_0 + k) / (alpha_0 + beta_0 + n)
        lo, hi = beta_dist.ppf([0.025, 0.975], alpha_0 + k, beta_0 + (n - k))
        shrunk.append(
            {
                "segment": f"{dev} | {br}",
                "visitors": n,
                "raw_rate_pct": round((k / n) * 100.0, 2),
                "shrunk_pct": round(mean_shrunk * 100.0, 2),
                "ci95_pct": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
            }
        )
    shrunk.sort(key=lambda r: r["shrunk_pct"], reverse=True)

    return {
        "prob_safari_gt_other": round(float(np.mean(s_draws > o_draws)), 6),
        "diff_pp_ci95": [round(float(np.quantile(diff_pp, 0.025)), 2), round(float(np.quantile(diff_pp, 0.975)), 2)],
        "shrunk_segments": shrunk,
    }


def check_models_and_leakage(datasets: ExperimentDatasets, seed: int = 42) -> dict[str, Any]:
    """Compare Logistic Regression vs XGBoost on pre-click data, plus request_time leakage trap."""
    tv = datasets.treatment_visitors.copy()
    y = tv["is_buy_now"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    cat_cols = ["device", "browser", "operating_system", "protocol"]
    num_cols = ["ist_hour", "ist_dayofweek", "is_ipv6"]
    x_pre = tv[cat_cols + num_cols].copy()
    x_pre["is_ipv6"] = x_pre["is_ipv6"].astype(int)

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    scores = {}
    models = {
        "LogisticRegression": LogisticRegression(C=0.5, max_iter=1000),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=seed),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, clf in models.items():
            probs = cross_val_predict(Pipeline([("p", prep), ("c", clf)]), x_pre, y, cv=cv, method="predict_proba")[:, 1]
            scores[name] = round(float(roc_auc_score(y, probs)), 4)

    ols_preds = cross_val_predict(Pipeline([("p", prep), ("r", LinearRegression())]), x_pre, y, cv=cv)

    # Leakage trap: adding post-click request_time lets XGBoost peek at the 2x slower Buy Now clock.
    x_leak = x_pre.copy()
    x_leak["request_time"] = tv["request_time"].to_numpy()
    prep_leak = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols + ["request_time"]),
    ])
    leak_probs = cross_val_predict(
        Pipeline([("p", prep_leak), ("c", models["XGBoost"])]), x_leak, y, cv=cv, method="predict_proba"
    )[:, 1]

    return {
        "pre_click_roc_auc": scores,
        "ols_negative_predictions": int((ols_preds < 0.0).sum()),
        "leaked_xgb_roc_auc": round(float(roc_auc_score(y, leak_probs)), 4),
    }


def check_missing_page_views() -> list[dict[str, Any]]:
    """Show true CTR lift across unknown Control and Treatment page-view counts."""
    # Exact formulas (Missing Page-View CTR Lift):
    # CTR (%) = (4,200 / Assumed Page Views) * 100
    # Implied Lift (pp) = Treatment CTR - Control CTR
    views = [25_000, 40_000, 50_000, 60_000, 80_000]
    return [
        {
            "control_views": cv_,
            "treatment_views": tv_,
            "true_lift_pp": round(((4200 / tv_) - (4200 / cv_)) * 100.0, 2),
        }
        for cv_ in views
        for tv_ in views
    ]


def run_all_checks(
    control_log_path: Path = DEFAULT_CONTROL_LOG,
    treatment_log_path: Path = DEFAULT_TREATMENT_LOG,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run every check cleanly and write outputs/analysis_results.json."""
    datasets = load_experiment_datasets(control_log_path, treatment_log_path)
    results = {
        "unparsed_lines": datasets.unparsed_line_counts,
        "baseline": check_baseline(datasets),
        "repeats_and_ios": check_repeats_and_ios(datasets),
        "server_speed": check_server_speed(datasets),
        "bayesian": check_bayesian_and_shrinkage(datasets),
        "ml_and_leakage": check_models_and_leakage(datasets),
        "missing_page_view_grid": check_missing_page_views(),
    }
    target_dir = output_dir or (PROJECT_ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "analysis_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_all_checks()
    print("Baseline:", out["baseline"])
    print("iOS split:", out["repeats_and_ios"]["ios_safari_percent"], "vs", out["repeats_and_ios"]["ios_chrome_percent"])
    print("Latency ratio:", out["server_speed"]["buy_now_vs_atc_median_ratio"])
    print("ML & Leakage:", out["ml_and_leakage"])
