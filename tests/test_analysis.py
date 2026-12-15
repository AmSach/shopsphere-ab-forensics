"""Clean automated verification checks for parser, analysis, bandits/NN, and dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path

from shopsphere_ab.analysis import run_all_checks
from shopsphere_ab.bandits_and_nn import run_bandit_sweep, train_simple_nn
from shopsphere_ab.parser import PROJECT_ROOT, load_experiment_datasets


def test_parser_and_baseline() -> None:
    ds = load_experiment_datasets()
    assert ds.unparsed_line_counts == {"control": 0, "treatment": 0}
    assert len(ds.control_clicks) == 5000
    assert len(ds.treatment_clicks) == 5000

    res = run_all_checks()
    base = res["baseline"]
    assert base["control_unique_visitors"] == 4200
    assert base["treatment_unique_visitors"] == 4200
    assert base["crossover_visitors"] == 0
    assert base["device_balance"] == {"control": {"desktop": 1000, "mobile": 4000}, "treatment": {"desktop": 1000, "mobile": 4000}}
    assert base["overall_buy_now_percent"] == 5.0
    assert base["mobile_safari_percent"] == 14.93
    assert base["other_percent"] == 4.67
    assert math.isclose(base["fisher_odds_ratio"], 3.579, abs_tol=0.01)
    assert base["fisher_p_value"] < 1e-5


def test_ios_speed_bayes_and_leakage_checks() -> None:
    res = run_all_checks()
    ios = res["repeats_and_ios"]
    assert ios["repeat_visitors"] == 736
    assert ios["repeat_visitors_who_switched_cta"] == 0
    assert ios["ios_safari_percent"] == 14.93
    assert ios["ios_chrome_percent"] == 4.29
    assert ios["ios_fisher_p_value"] < 0.005

    spd = res["server_speed"]
    assert spd["overall_variant_guardrails"]["control"]["median_s"] == 0.075
    assert spd["overall_variant_guardrails"]["treatment"]["median_s"] == 0.08
    assert spd["buy_now_vs_atc_median_ratio"] > 1.8
    assert spd["control_slow_gt_500ms"] == 53
    assert spd["treatment_slow_gt_500ms"] == 106

    assert res["bayesian"]["prob_safari_gt_other"] > 0.999

    ml = res["ml_and_leakage"]
    assert ml["pre_click_roc_auc"]["LogisticRegression"] > 0.54
    assert ml["leaked_xgb_roc_auc"] > 0.84
    assert ml["ols_negative_predictions"] > 0


def test_simple_nn_bandits_and_artifacts() -> None:
    ds = load_experiment_datasets()
    nn_res = train_simple_nn(ds.treatment_visitors, epochs=80)
    assert 0.50 <= nn_res["oof_roc_auc"] <= 0.75

    sweep = run_bandit_sweep(ds.treatment_visitors)
    lam_1 = next(row for row in sweep if row["lambda_penalty"] == 1.0)
    assert lam_1["thompson_sampling_utility"] > lam_1["static_100_utility"]

    for rel in [
        "outputs/dashboard.html",
        "vercel.json",
        "notebooks/shopsphere_simple_submission.ipynb",
        "README.md",
        "LINKEDIN_POST.md",
        "docs/FIRST_PRINCIPLES_GUIDE.md",
        "docs/ASSIGNMENT_COVERAGE_AND_BEYOND.md",
    ]:
        assert (Path(PROJECT_ROOT) / rel).exists(), f"Missing {rel}"

    for doc in ["README.md", "LINKEDIN_POST.md", "docs/FIRST_PRINCIPLES_GUIDE.md", "docs/ASSIGNMENT_COVERAGE_AND_BEYOND.md"]:
        text = (Path(PROJECT_ROOT) / doc).read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text

    dashboard_html = (Path(PROJECT_ROOT) / "outputs" / "dashboard.html").read_text(encoding="utf-8")
    assert 'id="tab-btn-guide"' in dashboard_html
    assert 'id="panel-guide"' in dashboard_html
    assert 'id="tab-btn-beyond"' in dashboard_html
    assert 'id="panel-beyond"' in dashboard_html
    assert dashboard_html.count('class="chart-explain"') == 7
    assert "Say out loud:" in dashboard_html
    assert "Five Big Things We Uncovered" in dashboard_html
    assert "07_ols_vs_logistic_and_all_models.png" in dashboard_html
    assert (Path(PROJECT_ROOT) / "outputs" / "charts" / "07_ols_vs_logistic_and_all_models.png").exists()
