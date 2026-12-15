"""Automated verification suite for the 10-pass ShopSphere A/B forensic pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

from shopsphere_ab.parser import PROJECT_ROOT, load_experiment_datasets
from shopsphere_ab.pipeline import run_all_passes


def test_log_integrity_and_pass_1_baseline() -> None:
    datasets = load_experiment_datasets()
    assert datasets.unparsed_line_counts == {"control": 0, "treatment": 0}
    assert len(datasets.control_clicks) == 5000
    assert len(datasets.treatment_clicks) == 5000

    results = run_all_passes()
    p1 = results["pass_1_baseline"]
    assert p1["control_unique_visitors"] == 4200
    assert p1["treatment_unique_visitors"] == 4200
    assert p1["crossover_visitors"] == 0
    assert p1["overall_buy_now_percent"] == 5.0
    assert p1["mobile_safari_percent"] == 14.93
    assert p1["other_percent"] == 4.67
    assert math.isclose(p1["fisher_odds_ratio"], 3.579, abs_tol=0.01)
    assert p1["fisher_p_value"] < 1e-5


def test_forensic_causal_sre_bayesian_and_ml_invariants() -> None:
    results = run_all_passes()

    # Pass 2: 100% repeat-clicker CTA lock-in
    p2 = results["pass_2_forensics"]
    assert p2["treatment_repeat_visitors"] == 736
    assert p2["repeat_visitors_who_switched_cta"] == 0

    # Pass 3: Within-iOS natural experiment (Safari 14.93% vs Chrome 4.29%)
    ios = results["pass_3_causal"]["within_ios_natural_experiment"]
    assert ios["ios_safari_percent"] == 14.93
    assert ios["ios_chrome_percent"] == 4.29
    assert ios["within_ios_fisher_p"] < 0.005

    # Pass 4: Buy Now endpoint ~1.94x slower median & 2x >0.5s tail spikes
    p4 = results["pass_4_sre_latency"]
    assert p4["buy_now_vs_atc_median_ratio"] > 1.8
    assert p4["treatment_slow_gt_500ms"] == 106
    assert p4["control_slow_gt_500ms"] == 53

    # Pass 5: Bayesian posterior dominance
    p5 = results["pass_5_bayesian"]
    assert p5["prob_safari_gt_other"] > 0.999

    # Pass 6: Pre-click Logistic beats XGBoost & MLP; leaked XGBoost exposes >0.84 trap; OLS emits negatives
    p6 = results["pass_6_ml_leakage"]
    auc_by_model = {row["model"]: row["oof_roc_auc"] for row in p6["benchmark_table"]}
    assert auc_by_model["Logistic Regression (L2, pre-click)"] > auc_by_model["XGBoost (pre-click, depth=3)"]
    assert auc_by_model["Logistic Regression (L2, pre-click)"] > auc_by_model["Neural Net MLP (32-16, pre-click)"]
    assert auc_by_model["XGBoost (LEAKED: adds request_time)"] > 0.84
    assert p6["ols_linear_regression_diagnostics"]["negative_probability_predictions"] > 0


def test_gpu_training_results_artifacts() -> None:
    gpu_path = Path(PROJECT_ROOT) / "outputs" / "gpu_training_results.json"
    assert gpu_path.exists()
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))

    assert gpu["hardware"]["device"] == "cuda"
    assert "RTX 5070" in gpu["hardware"]["gpu_name"]

    t1 = gpu["track_1_classifier_hill_climb"]
    assert len(t1["hill_climb_ledger"]) == 7
    assert all(row["oof_roc_auc"] < 0.75 for row in t1["hill_climb_ledger"])
    bp = t1["pytorch_backprop_history"]
    assert len(bp) == 40
    assert bp[-1]["train_loss"] < bp[0]["train_loss"]
    assert all(row["grad_l2_norm"] > 0 for row in bp)

    t2 = gpu["track_2_contextual_bandit"]
    assert len(t2["policy_summary"]) == 5
    assert t2["bandit_backprop_updates"] > 0

    t3 = gpu["track_3_latency_predictor"]
    assert len(t3["latency_regression_benchmark"]) == 4
    assert len(t3["slow_spike_classification_benchmark"]) == 2


def test_grokking_frontier_dashboard_and_linkedin_artifacts() -> None:
    gb_path = Path(PROJECT_ROOT) / "outputs" / "grokking_and_bandit_results.json"
    assert gb_path.exists()
    gb = json.loads(gb_path.read_text(encoding="utf-8"))
    assert gb["hardware"]["device"] == "cuda"
    assert "RTX 5070" in gb["hardware"]["gpu_name"]
    assert len(gb["grokking_stress_test"]["histories"]["wd_0.15_heavy_grokking"]) == 120
    assert len(gb["bandit_cost_frontier"]["frontier"]) == 7

    dash_path = Path(PROJECT_ROOT) / "outputs" / "dashboard.html"
    vercel_path = Path(PROJECT_ROOT) / "vercel.json"
    post_path = Path(PROJECT_ROOT) / "LINKEDIN_POST.md"
    readme_path = Path(PROJECT_ROOT) / "README.md"
    guide_path = Path(PROJECT_ROOT) / "docs" / "FIRST_PRINCIPLES_GUIDE.md"
    assert dash_path.exists()
    assert vercel_path.exists()
    assert json.loads(vercel_path.read_text(encoding="utf-8"))["rewrites"][0]["destination"] == "/outputs/dashboard.html"
    assert post_path.exists()
    assert guide_path.exists()
    for doc in [post_path, readme_path, guide_path]:
        text = doc.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text
