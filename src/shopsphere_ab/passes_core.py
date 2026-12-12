"""Layer 1: Analytical Passes 1 through 5 (Baseline, Forensics, Causal, SRE, Bayesian)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu

from shopsphere_ab.parser import ExperimentDatasets


def compute_wilson_interval(
    successes: int,
    trials: int,
    z_score: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if trials == 0:
        return (0.0, 0.0)
    proportion = successes / trials
    z_squared = z_score ** 2
    denominator = 1.0 + z_squared / trials
    center = (proportion + z_squared / (2.0 * trials)) / denominator
    half_width = (
        z_score
        * np.sqrt((proportion * (1.0 - proportion) + z_squared / (4.0 * trials)) / trials)
        / denominator
    )
    return (max(0.0, float(center - half_width)), min(1.0, float(center + half_width)))


def compute_e_value(risk_ratio: float) -> float:
    """Compute VanderWeele & Ding E-value for an observed risk ratio (> 1)."""
    if risk_ratio <= 1.0:
        return 1.0
    return float(risk_ratio + np.sqrt(risk_ratio * (risk_ratio - 1.0)))


# ---------------------------------------------------------------------------
# PASS 1 (Level 1 - Compliance / Textbook Mode)
# ---------------------------------------------------------------------------
def run_pass_1_baseline(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Replicate Steps 1-22 exactly: balance checks, deduplication, Fisher exact, guardrails."""
    # Step 1: Verify row counts, visitor counts, and zero variant crossover.
    control_visitor_ids = set(datasets.control_clicks["visitor_id"])
    treatment_visitor_ids = set(datasets.treatment_clicks["visitor_id"])
    crossover_count = len(control_visitor_ids & treatment_visitor_ids)

    # Step 2: Compute overall Buy Now uptake and Mobile Safari vs Other breakdown.
    treatment_visitors = datasets.treatment_visitors
    overall_buy_now_count = int(treatment_visitors["is_buy_now"].sum())
    overall_visitors_count = int(len(treatment_visitors))
    overall_buy_now_rate = overall_buy_now_count / overall_visitors_count

    subgroup_summary = (
        treatment_visitors.groupby("visitor_group")
        .agg(
            visitors=("visitor_id", "count"),
            buy_now_visitors=("is_buy_now", "sum"),
            buy_now_rate=("is_buy_now", "mean"),
        )
    )
    safari_rate = float(subgroup_summary.loc["Mobile Safari", "buy_now_rate"])
    other_rate = float(subgroup_summary.loc["Other visitors", "buy_now_rate"])
    percentage_point_diff = (safari_rate - other_rate) * 100.0
    relative_rate = safari_rate / other_rate

    # Step 3: Run two-sided Fisher's exact test on the 2x2 contingency table.
    contingency_table = pd.crosstab(
        treatment_visitors["visitor_group"],
        treatment_visitors["cta"],
    ).loc[["Mobile Safari", "Other visitors"], ["buy_now", "add_to_cart"]]
    odds_ratio, fisher_p_value = fisher_exact(contingency_table.to_numpy())

    # Step 4: Compute variant-level operational guardrails (as in Step 20 of the guide).
    variant_guardrails = (
        datasets.combined_clicks.groupby("variant")
        .agg(
            requests=("request_id", "count"),
            success_rate=("is_http_success", "mean"),
            median_seconds=("request_time", "median"),
            p95_seconds=("request_time", lambda values: values.quantile(0.95)),
        )
    )

    return {
        "pass_number": 1,
        "level": "Level 1 - Compliance / Textbook Baseline",
        "thinking_mode": "Exact Specification Verification",
        "control_rows": int(len(datasets.control_clicks)),
        "treatment_rows": int(len(datasets.treatment_clicks)),
        "combined_rows": int(len(datasets.combined_clicks)),
        "control_unique_visitors": len(control_visitor_ids),
        "treatment_unique_visitors": len(treatment_visitor_ids),
        "crossover_visitors": crossover_count,
        "overall_buy_now_visitors": overall_buy_now_count,
        "overall_buy_now_percent": round(overall_buy_now_rate * 100.0, 2),
        "mobile_safari_visitors": int(subgroup_summary.loc["Mobile Safari", "visitors"]),
        "mobile_safari_buy_now": int(subgroup_summary.loc["Mobile Safari", "buy_now_visitors"]),
        "mobile_safari_percent": round(safari_rate * 100.0, 2),
        "other_visitors": int(subgroup_summary.loc["Other visitors", "visitors"]),
        "other_buy_now": int(subgroup_summary.loc["Other visitors", "buy_now_visitors"]),
        "other_percent": round(other_rate * 100.0, 2),
        "percentage_point_diff": round(percentage_point_diff, 2),
        "relative_rate": round(relative_rate, 2),
        "fisher_odds_ratio": round(float(odds_ratio), 3),
        "fisher_p_value": float(fisher_p_value),
        "variant_guardrails": variant_guardrails.round(4).to_dict(orient="index"),
    }


# ---------------------------------------------------------------------------
# PASS 2 (Level 2 - Forensic Data Engineering Mode)
# ---------------------------------------------------------------------------
def run_pass_2_forensics(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Audit raw log structure, repeat-clicker lock-in, protocols, and IP families."""
    treatment_clicks = datasets.treatment_clicks.sort_values(["visitor_id", "timestamp"])

    # Step 1: Analyze repeat-click behavior across all treatment visitors.
    clicks_per_visitor = treatment_clicks["visitor_id"].value_counts()
    repeat_visitor_ids = clicks_per_visitor[clicks_per_visitor > 1].index
    repeat_clicks = treatment_clicks[treatment_clicks["visitor_id"].isin(repeat_visitor_ids)]

    repeat_summary = repeat_clicks.groupby("visitor_id").agg(
        click_count=("cta", "count"),
        unique_ctas=("cta", "nunique"),
        first_cta=("cta", "first"),
        last_cta=("cta", "last"),
        first_status=("status", "first"),
        span_seconds=("timestamp", lambda ts: (ts.max() - ts.min()).total_seconds()),
    )

    cta_switch_count = int((repeat_summary["unique_ctas"] > 1).sum())
    error_initiated_repeats = int((repeat_summary["first_status"] != 201).sum())
    median_repeat_gap_days = float(repeat_summary["span_seconds"].median() / 86400.0)

    # Step 2: Check protocol mix (HTTP/1.1, HTTP/2.0, HTTP/3.0) and IPv6 mix.
    protocol_mix = (
        pd.crosstab(
            [datasets.combined_clicks["variant"], datasets.combined_clicks["cta"]],
            datasets.combined_clicks["protocol"],
            normalize="index",
        )
        .mul(100.0)
        .round(2)
    )
    ipv6_buy_now = (
        datasets.treatment_visitors.groupby("is_ipv6")["is_buy_now"]
        .agg(["count", "sum", "mean"])
        .assign(rate_pct=lambda df: (df["mean"] * 100.0).round(2))
    )

    # Step 3: Check click-level vs visitor-level Buy Now rate stability (robustness to dedup).
    click_level_buy_now_pct = float(datasets.treatment_clicks["is_buy_now"].mean() * 100.0)
    visitor_level_buy_now_pct = float(datasets.treatment_visitors["is_buy_now"].mean() * 100.0)

    return {
        "pass_number": 2,
        "level": "Level 2 - Forensic Data Engineering",
        "thinking_mode": "Adversarial Log & Session Forensics",
        "unparsed_lines": datasets.unparsed_line_counts,
        "treatment_repeat_visitors": int(len(repeat_summary)),
        "repeat_click_distribution": {int(k): int(v) for k, v in clicks_per_visitor.value_counts().sort_index().items()},
        "repeat_visitors_who_switched_cta": cta_switch_count,
        "repeat_visitors_starting_with_error": error_initiated_repeats,
        "median_repeat_gap_days": round(median_repeat_gap_days, 2),
        "click_level_buy_now_percent": round(click_level_buy_now_pct, 2),
        "visitor_level_buy_now_percent": round(visitor_level_buy_now_pct, 2),
        "protocol_mix_pct": {f"{idx[0]}|{idx[1]}": row.to_dict() for idx, row in protocol_mix.iterrows()},
        "ipv6_buy_now_summary": ipv6_buy_now[["count", "sum", "rate_pct"]].to_dict(orient="index"),
    }


# ---------------------------------------------------------------------------
# PASS 3 (Level 3 - Causal Inference & Confounder Dissection Mode)
# ---------------------------------------------------------------------------
def run_pass_3_causal(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Run within-iOS natural experiment, OS x Browser dissection, and E-value sensitivity."""
    tv = datasets.treatment_visitors

    # Step 1: Isolate iOS mobile visitors (Safari vs Chrome) to hold Apple hardware constant.
    ios_mobile = tv[(tv["operating_system"] == "iOS") & (tv["device"] == "mobile")]
    ios_table = pd.crosstab(ios_mobile["browser"], ios_mobile["cta"]).loc[
        ["safari", "chrome"], ["buy_now", "add_to_cart"]
    ]
    ios_odds_ratio, ios_fisher_p = fisher_exact(ios_table.to_numpy())

    ios_safari_n = int(ios_table.loc["safari"].sum())
    ios_safari_bn = int(ios_table.loc["safari", "buy_now"])
    ios_chrome_n = int(ios_table.loc["chrome"].sum())
    ios_chrome_bn = int(ios_table.loc["chrome", "buy_now"])

    ios_safari_rate = ios_safari_bn / ios_safari_n
    ios_chrome_rate = ios_chrome_bn / ios_chrome_n
    ios_relative_risk = ios_safari_rate / ios_chrome_rate

    # Step 2: Compute VanderWeele E-value for both overall Mobile Safari and within-iOS Safari.
    overall_safari_rate = float(tv.loc[tv["is_mobile_safari"], "is_buy_now"].mean())
    overall_other_rate = float(tv.loc[~tv["is_mobile_safari"], "is_buy_now"].mean())
    overall_rr = overall_safari_rate / overall_other_rate

    # Step 3: Check Windows Desktop Chrome vs macOS/Linux Desktop Chrome anomaly.
    desktop_chrome = tv[(tv["device"] == "desktop") & (tv["browser"] == "chrome")]
    desktop_os_table = (
        desktop_chrome.groupby("operating_system")["is_buy_now"]
        .agg(visitors="count", buy_now="sum", rate="mean")
        .assign(rate_pct=lambda df: (df["rate"] * 100.0).round(2))
    )
    windows_vs_nonwindows_ct = pd.crosstab(
        desktop_chrome["operating_system"] == "Windows",
        desktop_chrome["cta"],
    ).loc[[True, False], ["buy_now", "add_to_cart"]]
    windows_or, windows_p = fisher_exact(windows_vs_nonwindows_ct.to_numpy())

    # Step 4: Full OS x Device x Browser table with Wilson 95% confidence intervals.
    segment_rows = []
    for (os_name, device_name, browser_name), grp in tv.groupby(
        ["operating_system", "device", "browser"]
    ):
        trials = int(len(grp))
        successes = int(grp["is_buy_now"].sum())
        ci_low, ci_high = compute_wilson_interval(successes, trials)
        segment_rows.append(
            {
                "operating_system": os_name,
                "device": device_name,
                "browser": browser_name,
                "visitors": trials,
                "buy_now": successes,
                "rate_pct": round((successes / trials) * 100.0, 2),
                "wilson_low_pct": round(ci_low * 100.0, 2),
                "wilson_high_pct": round(ci_high * 100.0, 2),
            }
        )

    return {
        "pass_number": 3,
        "level": "Level 3 - Causal Inference & Confounder Dissection",
        "thinking_mode": "Natural Experiment & Sensitivity Analysis",
        "within_ios_natural_experiment": {
            "ios_safari_visitors": ios_safari_n,
            "ios_safari_buy_now": ios_safari_bn,
            "ios_safari_percent": round(ios_safari_rate * 100.0, 2),
            "ios_chrome_visitors": ios_chrome_n,
            "ios_chrome_buy_now": ios_chrome_bn,
            "ios_chrome_percent": round(ios_chrome_rate * 100.0, 2),
            "within_ios_pp_diff": round((ios_safari_rate - ios_chrome_rate) * 100.0, 2),
            "within_ios_relative_risk": round(ios_relative_risk, 2),
            "within_ios_odds_ratio": round(float(ios_odds_ratio), 3),
            "within_ios_fisher_p": float(ios_fisher_p),
            "within_ios_e_value": round(compute_e_value(ios_relative_risk), 2),
        },
        "overall_safari_e_value": round(compute_e_value(overall_rr), 2),
        "desktop_chrome_by_os": desktop_os_table[["visitors", "buy_now", "rate_pct"]].to_dict(orient="index"),
        "windows_desktop_chrome_fisher_or": round(float(windows_or), 3),
        "windows_desktop_chrome_fisher_p": float(windows_p),
        "full_segment_table": segment_rows,
    }


# ---------------------------------------------------------------------------
# PASS 4 (Level 4 - Systems & SRE Latency Forensics Mode)
# ---------------------------------------------------------------------------
def run_pass_4_sre_latency(datasets: ExperimentDatasets) -> dict[str, Any]:
    """Expose endpoint-level 2x Buy Now latency penalty, tail spikes, and error taxonomy."""
    clicks = datasets.combined_clicks

    # Step 1: Compute endpoint-level latency percentiles (median, p90, p95, p99, max).
    endpoint_latency = (
        clicks.groupby(["variant", "cta"])["request_time"]
        .agg(
            requests="count",
            mean_s="mean",
            median_s="median",
            p90_s=lambda s: s.quantile(0.90),
            p95_s=lambda s: s.quantile(0.95),
            p99_s=lambda s: s.quantile(0.99),
            max_s="max",
            slow_gt_500ms=lambda s: int((s > 0.5).sum()),
        )
    )

    # Step 2: Run Mann-Whitney U test comparing Buy Now latency vs Treatment Add-to-Cart latency.
    treat_atc_rt = datasets.treatment_clicks.loc[
        datasets.treatment_clicks["cta"] == "add_to_cart", "request_time"
    ]
    treat_bn_rt = datasets.treatment_clicks.loc[
        datasets.treatment_clicks["cta"] == "buy_now", "request_time"
    ]
    u_stat, latency_mwu_p = mannwhitneyu(treat_bn_rt, treat_atc_rt, alternative="two-sided")

    # Step 3: Compare tail-latency incident counts (> 0.5s) across control vs treatment.
    control_slow = int((datasets.control_clicks["request_time"] > 0.5).sum())
    treatment_slow = int((datasets.treatment_clicks["request_time"] > 0.5).sum())
    slow_ct = np.array([
        [treatment_slow, len(datasets.treatment_clicks) - treatment_slow],
        [control_slow, len(datasets.control_clicks) - control_slow],
    ])
    _, slow_chi2_p, _, _ = chi2_contingency(slow_ct)

    # Step 4: Identify top incident dates for slow requests (> 0.5s).
    daily_slow = (
        clicks[clicks["request_time"] > 0.5]
        .groupby(["ist_date", "variant"])
        .size()
        .unstack(fill_value=0)
    )
    daily_slow["total_slow"] = daily_slow.sum(axis=1)
    top_incident_days = (
        daily_slow.sort_values("total_slow", ascending=False)
        .head(5)
        .reset_index()
        .assign(ist_date=lambda df: df["ist_date"].astype(str))
        .to_dict(orient="records")
    )

    # Step 5: HTTP status code error taxonomy by variant and CTA.
    error_taxonomy = pd.crosstab([clicks["variant"], clicks["cta"]], clicks["status"])

    return {
        "pass_number": 4,
        "level": "Level 4 - Systems & SRE Latency Forensics",
        "thinking_mode": "Endpoint Tail-Latency & Reliability Engineering",
        "endpoint_latency": {
            f"{idx[0]}|{idx[1]}": {
                k: (int(v) if k in {"requests", "slow_gt_500ms"} else round(float(v), 4))
                for k, v in row.items()
            }
            for idx, row in endpoint_latency.iterrows()
        },
        "buy_now_vs_atc_median_ratio": round(
            float(treat_bn_rt.median() / treat_atc_rt.median()), 2
        ),
        "buy_now_vs_atc_mwu_stat": float(u_stat),
        "buy_now_vs_atc_mwu_p": float(latency_mwu_p),
        "control_slow_gt_500ms": control_slow,
        "treatment_slow_gt_500ms": treatment_slow,
        "slow_incident_ratio": round(treatment_slow / max(control_slow, 1), 2),
        "slow_incident_chi2_p": float(slow_chi2_p),
        "top_slow_incident_days": top_incident_days,
        "error_taxonomy": {
            f"{idx[0]}|{idx[1]}": {int(code): int(cnt) for code, cnt in row.items()}
            for idx, row in error_taxonomy.iterrows()
        },
    }


# ---------------------------------------------------------------------------
# PASS 5 (Level 5 - Bayesian & Hierarchical Empirical Bayes Mode)
# ---------------------------------------------------------------------------
def run_pass_5_bayesian(
    datasets: ExperimentDatasets,
    n_draws: int = 100_000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute Beta-Binomial posteriors, P(Safari > Other), and Empirical Bayes shrinkage."""
    rng = np.random.default_rng(random_seed)
    tv = datasets.treatment_visitors

    # Step 1: Beta(1, 1) uniform conjugate posterior for Mobile Safari vs Other visitors.
    safari_mask = tv["is_mobile_safari"]
    safari_success = int(tv.loc[safari_mask, "is_buy_now"].sum())
    safari_trials = int(safari_mask.sum())
    other_success = int(tv.loc[~safari_mask, "is_buy_now"].sum())
    other_trials = int((~safari_mask).sum())

    safari_draws = rng.beta(1 + safari_success, 1 + safari_trials - safari_success, size=n_draws)
    other_draws = rng.beta(1 + other_success, 1 + other_trials - other_success, size=n_draws)
    diff_pp_draws = (safari_draws - other_draws) * 100.0
    rr_draws = safari_draws / other_draws

    # Step 2: Exact posterior probabilities including ROPE (> +2.0 percentage points practical threshold).
    prob_safari_beats_other = float(np.mean(safari_draws > other_draws))
    prob_lift_gt_5pp = float(np.mean(diff_pp_draws > 5.0))
    prob_lift_gt_2pp = float(np.mean(diff_pp_draws > 2.0))

    # Step 3: Empirical Bayes shrinkage across all (device, browser) cells using global prior.
    # Prior strength M = 40 pseudo-observations centered at global Buy Now rate (~5%).
    global_rate = float(tv["is_buy_now"].mean())
    prior_strength = 40.0
    alpha_prior = global_rate * prior_strength
    beta_prior = (1.0 - global_rate) * prior_strength

    shrinkage_rows = []
    for (device_name, browser_name), grp in tv.groupby(["device", "browser"]):
        n_obs = int(len(grp))
        k_obs = int(grp["is_buy_now"].sum())
        raw_rate = k_obs / n_obs
        post_alpha = alpha_prior + k_obs
        post_beta = beta_prior + (n_obs - k_obs)
        eb_mean = post_alpha / (post_alpha + post_beta)
        eb_low, eb_high = beta_dist.ppf([0.025, 0.975], post_alpha, post_beta)
        shrinkage_rows.append(
            {
                "segment": f"{device_name} | {browser_name}",
                "visitors": n_obs,
                "buy_now": k_obs,
                "raw_rate_pct": round(raw_rate * 100.0, 2),
                "eb_shrunk_pct": round(eb_mean * 100.0, 2),
                "eb_ci95_low_pct": round(float(eb_low) * 100.0, 2),
                "eb_ci95_high_pct": round(float(eb_high) * 100.0, 2),
            }
        )

    shrinkage_rows.sort(key=lambda row: row["eb_shrunk_pct"], reverse=True)

    return {
        "pass_number": 5,
        "level": "Level 5 - Bayesian & Hierarchical Empirical Bayes",
        "thinking_mode": "Posterior Uncertainty & Small-Sample Shrinkage",
        "n_monte_carlo_draws": n_draws,
        "safari_posterior_mean_pct": round(float(safari_draws.mean() * 100.0), 2),
        "safari_ci95_pct": [
            round(float(np.quantile(safari_draws, 0.025) * 100.0), 2),
            round(float(np.quantile(safari_draws, 0.975) * 100.0), 2),
        ],
        "other_posterior_mean_pct": round(float(other_draws.mean() * 100.0), 2),
        "other_ci95_pct": [
            round(float(np.quantile(other_draws, 0.025) * 100.0), 2),
            round(float(np.quantile(other_draws, 0.975) * 100.0), 2),
        ],
        "diff_pp_posterior_mean": round(float(diff_pp_draws.mean()), 2),
        "diff_pp_ci95": [
            round(float(np.quantile(diff_pp_draws, 0.025)), 2),
            round(float(np.quantile(diff_pp_draws, 0.975)), 2),
        ],
        "rr_posterior_median": round(float(np.median(rr_draws)), 2),
        "rr_ci95": [
            round(float(np.quantile(rr_draws, 0.025)), 2),
            round(float(np.quantile(rr_draws, 0.975)), 2),
        ],
        "prob_safari_gt_other": round(prob_safari_beats_other, 6),
        "prob_lift_gt_2pp_rope": round(prob_lift_gt_2pp, 6),
        "prob_lift_gt_5pp": round(prob_lift_gt_5pp, 6),
        "empirical_bayes_segments": shrinkage_rows,
    }
