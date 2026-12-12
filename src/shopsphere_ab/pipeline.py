"""Layer 3: End-to-end 10-pass orchestrator writing JSON outputs and summary reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shopsphere_ab.parser import (
    DEFAULT_CONTROL_LOG,
    DEFAULT_TREATMENT_LOG,
    PROJECT_ROOT,
    load_experiment_datasets,
)
from shopsphere_ab.passes_advanced import (
    run_pass_6_ml_and_leakage,
    run_pass_7_resampling_and_power,
    run_pass_8_ux_and_denominator_bounds,
    run_pass_9_adversarial_cfo,
)
from shopsphere_ab.passes_core import (
    run_pass_1_baseline,
    run_pass_2_forensics,
    run_pass_3_causal,
    run_pass_4_sre_latency,
    run_pass_5_bayesian,
)


def run_all_passes(
    control_log_path: Path = DEFAULT_CONTROL_LOG,
    treatment_log_path: Path = DEFAULT_TREATMENT_LOG,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Passes 1 through 9 and persist the consolidated Pass 10 master payload."""
    datasets = load_experiment_datasets(control_log_path, treatment_log_path)

    pass_1 = run_pass_1_baseline(datasets)
    pass_2 = run_pass_2_forensics(datasets)
    pass_3 = run_pass_3_causal(datasets)
    pass_4 = run_pass_4_sre_latency(datasets)
    pass_5 = run_pass_5_bayesian(datasets)
    pass_6 = run_pass_6_ml_and_leakage(datasets)
    pass_7 = run_pass_7_resampling_and_power(datasets)
    pass_8 = run_pass_8_ux_and_denominator_bounds(datasets)
    pass_9 = run_pass_9_adversarial_cfo(pass_1, pass_3, pass_4, pass_6)

    master_results = {
        "project": "ShopSphere BrewCraft Kettle A/B Test - 10-Pass Multi-Framing Forensics",
        "pass_1_baseline": pass_1,
        "pass_2_forensics": pass_2,
        "pass_3_causal": pass_3,
        "pass_4_sre_latency": pass_4,
        "pass_5_bayesian": pass_5,
        "pass_6_ml_leakage": pass_6,
        "pass_7_resampling_power": pass_7,
        "pass_8_ux_denominator_bounds": pass_8,
        "pass_9_adversarial_cfo": pass_9,
        "pass_10_production_synthesis": {
            "pass_number": 10,
            "level": "Level 10 - Production Package, Visual Suite & Colab Master Notebook",
            "thinking_mode": "Reproducible Software Engineering & Executive Storytelling",
            "artifacts_root": str(PROJECT_ROOT),
        },
    }

    target_dir = output_dir or (PROJECT_ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "ten_pass_results.json"
    json_path.write_text(json.dumps(master_results, indent=2), encoding="utf-8")
    return master_results


if __name__ == "__main__":
    results = run_all_passes()
    print("Completed 10-pass pipeline. Keys:", list(results.keys()))
    print("Pass 1 Safari %:", results["pass_1_baseline"]["mobile_safari_percent"])
    print("Pass 3 Within-iOS Safari vs Chrome:",
          results["pass_3_causal"]["within_ios_natural_experiment"]["ios_safari_percent"],
          "vs",
          results["pass_3_causal"]["within_ios_natural_experiment"]["ios_chrome_percent"])
    print("Pass 4 Buy-Now median latency ratio:",
          results["pass_4_sre_latency"]["buy_now_vs_atc_median_ratio"])
    print("Pass 5 P(Safari > Other):",
          results["pass_5_bayesian"]["prob_safari_gt_other"])
    print("Pass 6 ML Benchmark:",
          [(r["model"], r["oof_roc_auc"]) for r in results["pass_6_ml_leakage"]["benchmark_table"]])
