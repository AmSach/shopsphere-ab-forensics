"""Layer 2: Publication-grade dark-editorial charts for the 10-pass forensic analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from shopsphere_ab.parser import PROJECT_ROOT, ExperimentDatasets, load_experiment_datasets
from shopsphere_ab.pipeline import run_all_passes

BG_COLOR = "#0b0d12"
CARD_COLOR = "#131722"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"
ACCENT_EMERALD = "#10b981"
ACCENT_SKY = "#38bdf8"
ACCENT_AMBER = "#f59e0b"
ACCENT_ROSE = "#f43f5e"
ACCENT_SLATE = "#64748b"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2a2f3a")
    ax.spines["bottom"].set_color("#2a2f3a")
    ax.grid(color=GRID_COLOR, linestyle=":", linewidth=0.8, alpha=0.75)


def plot_chart_1_causal_and_shrinkage(
    results: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Chart 1: Within-iOS natural experiment forest plot + Empirical Bayes shrinkage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel A: Major OS x Device x Browser segments (n >= 50) with Wilson 95% CIs.
    seg_df = pd.DataFrame(results["pass_3_causal"]["full_segment_table"])
    major = seg_df[seg_df["visitors"] >= 50].copy()
    major["label"] = (
        major["operating_system"] + " " + major["device"] + " " + major["browser"]
        + " (n=" + major["visitors"].astype(str) + ")"
    )
    major = major.sort_values("rate_pct", ascending=True)

    _style_axis(ax1)
    y_pos = np.arange(len(major))
    colors = []
    for _, row in major.iterrows():
        if row["operating_system"] == "iOS" and row["browser"] == "safari":
            colors.append(ACCENT_EMERALD)
        elif row["operating_system"] == "iOS" and row["browser"] == "chrome":
            colors.append(ACCENT_SKY)
        elif row["operating_system"] == "Windows" and row["browser"] == "chrome":
            colors.append(ACCENT_ROSE)
        else:
            colors.append(ACCENT_SLATE)

    x_err_low = major["rate_pct"] - major["wilson_low_pct"]
    x_err_high = major["wilson_high_pct"] - major["rate_pct"]
    ax1.errorbar(
        major["rate_pct"],
        y_pos,
        xerr=[x_err_low, x_err_high],
        fmt="none",
        ecolor="#475569",
        elinewidth=1.6,
        capsize=3.5,
        zorder=2,
    )
    ax1.scatter(major["rate_pct"], y_pos, color=colors, s=64, zorder=4, edgecolor=BG_COLOR, lw=1.0)
    ax1.axvline(5.0, color=ACCENT_AMBER, ls="--", lw=1.2, alpha=0.85, label="Overall Mean (5.00%)")

    for idx, (_, row) in enumerate(major.iterrows()):
        ax1.text(
            row["wilson_high_pct"] + 0.45,
            idx,
            f"{row['rate_pct']:.2f}%",
            color=TEXT_PRIMARY,
            va="center",
            fontsize=8.5,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(major["label"], color=TEXT_PRIMARY, fontsize=8.5)
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel("Buy Now Selection Rate (%) with Wilson 95% CI", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_title("Pass 3: Buy Now Rate by OS & Browser (Same-Phone Check)", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="lower right")

    # Panel B: Empirical Bayes shrinkage (raw vs shrunk) for top/bottom segments.
    eb_df = pd.DataFrame(results["pass_5_bayesian"]["empirical_bayes_segments"]).head(10).iloc[::-1]
    _style_axis(ax2)
    y_eb = np.arange(len(eb_df))
    ax2.hlines(y_eb, eb_df["raw_rate_pct"], eb_df["eb_shrunk_pct"], color="#475569", lw=1.8, zorder=2)
    ax2.scatter(eb_df["raw_rate_pct"], y_eb, color=ACCENT_SLATE, s=50, label="Raw Rate (%)", zorder=3)
    ax2.scatter(eb_df["eb_shrunk_pct"], y_eb, color=ACCENT_SKY, s=60, label="Empirical Bayes Shrunk (%)", zorder=4)
    ax2.axvline(5.0, color=ACCENT_AMBER, ls="--", lw=1.2, alpha=0.85)
    ax2.set_yticks(y_eb)
    ax2.set_yticklabels(
        eb_df["segment"] + " (n=" + eb_df["visitors"].astype(str) + ")",
        color=TEXT_PRIMARY,
        fontsize=8.5,
    )
    ax2.set_xlim(-0.5, 17.5)
    ax2.set_xlabel("Buy Now Rate (%): Raw vs Shrunk Toward 5% Prior", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_title("Pass 5: Adjusting Tiny Browser Groups Toward 5% Average", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="lower right")

    fig.suptitle("ShopSphere A/B Test: iPhone Safari vs Chrome & Small-Group Adjustment", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = output_dir / "01_causal_within_ios_and_eb_shrinkage.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def plot_chart_2_sre_latency(
    datasets: ExperimentDatasets,
    results: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Chart 2: Endpoint latency boxplot/quantiles + daily slow-request (>0.5s) timeline."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel A: Endpoint latency percentiles (median, p90, p95).
    lat = results["pass_4_sre_latency"]["endpoint_latency"]
    groups = ["control|add_to_cart", "treatment|add_to_cart", "treatment|buy_now"]
    labels = ["Control\nAdd to Cart\n(n=5,000)", "Treatment\nAdd to Cart\n(n=4,750)", "Treatment\nBuy Now\n(n=250)"]
    medians = [lat[g]["median_s"] * 1000 for g in groups]
    p95s = [lat[g]["p95_s"] * 1000 for g in groups]

    _style_axis(ax1)
    x_idx = np.arange(len(groups))
    width = 0.34
    bars_med = ax1.bar(x_idx - width / 2, medians, width, color=[ACCENT_SLATE, ACCENT_SKY, ACCENT_ROSE], label="Median Latency (ms)")
    bars_p95 = ax1.bar(x_idx + width / 2, p95s, width, color=[ACCENT_SLATE, ACCENT_SKY, ACCENT_ROSE], alpha=0.45, edgecolor=TEXT_PRIMARY, lw=0.8, label="P95 Latency (ms)")

    for bar in list(bars_med) + list(bars_p95):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{h:.0f}ms", ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8.5)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=9)
    ax1.set_ylim(0, 315)
    ax1.set_ylabel("Server Response Time (milliseconds)", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_title("Pass 4: Buy Now Endpoint Is 1.94x Slower at Median", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper left")

    # Panel B: Daily count of slow requests (> 0.5s) across August 2026.
    clicks = datasets.combined_clicks
    slow = clicks[clicks["request_time"] > 0.5]
    daily = slow.groupby(["ist_date", "variant"]).size().unstack(fill_value=0).sort_index()
    days = [str(d)[5:] for d in daily.index]

    _style_axis(ax2)
    x_d = np.arange(len(days))
    ax2.plot(x_d, daily.get("control", pd.Series(0, index=daily.index)), color=ACCENT_SLATE, lw=2.0, marker="o", ms=4, label=f"Control (total={results['pass_4_sre_latency']['control_slow_gt_500ms']})")
    ax2.plot(x_d, daily.get("treatment", pd.Series(0, index=daily.index)), color=ACCENT_ROSE, lw=2.2, marker="o", ms=4.5, label=f"Treatment (total={results['pass_4_sre_latency']['treatment_slow_gt_500ms']})")
    ax2.fill_between(x_d, daily.get("treatment", 0), color=ACCENT_ROSE, alpha=0.14)
    ax2.set_xticks(x_d[::4])
    ax2.set_xticklabels(days[::4], rotation=0, color=TEXT_MUTED, fontsize=8.5)
    ax2.set_ylabel("Daily Slow Requests (rt > 500 ms)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_xlabel("Date (August 2026, IST)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_title("Pass 4: Slow Requests (>500ms) Doubled in Treatment", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper left")

    fig.suptitle("ShopSphere Server Speed: Buy Now Latency & Slow-Request Spikes", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = output_dir / "02_sre_endpoint_latency_forensics.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def plot_chart_3_bayesian_and_peeking(
    results: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Chart 3: Beta-Binomial posterior density + sequential daily Fisher p-value trajectory."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel A: Beta-Binomial posteriors.
    p1 = results["pass_1_baseline"]
    p5 = results["pass_5_bayesian"]
    x_grid = np.linspace(0.01, 0.25, 600)
    pdf_safari = beta_dist.pdf(x_grid, 1 + p1["mobile_safari_buy_now"], 1 + p1["mobile_safari_visitors"] - p1["mobile_safari_buy_now"])
    pdf_other = beta_dist.pdf(x_grid, 1 + p1["other_buy_now"], 1 + p1["other_visitors"] - p1["other_buy_now"])

    _style_axis(ax1)
    ax1.plot(x_grid * 100, pdf_other, color=ACCENT_SLATE, lw=2.2, label=f"Other Visitors (mean {p5['other_posterior_mean_pct']:.2f}%)")
    ax1.fill_between(x_grid * 100, pdf_other, color=ACCENT_SLATE, alpha=0.25)
    ax1.plot(x_grid * 100, pdf_safari, color=ACCENT_EMERALD, lw=2.4, label=f"Mobile Safari (mean {p5['safari_posterior_mean_pct']:.2f}%)")
    ax1.fill_between(x_grid * 100, pdf_safari, color=ACCENT_EMERALD, alpha=0.25)
    ax1.text(
        13.2,
        max(pdf_other) * 0.58,
        f"P(Safari > Other) = {p5['prob_safari_gt_other']*100:.3f}%\n"
        f"P(Lift > +5 pp)   = {p5['prob_lift_gt_5pp']*100:.2f}%\n"
        f"95% Credible Lift = [{p5['diff_pp_ci95'][0]:.2f}, {p5['diff_pp_ci95'][1]:.2f}] pp",
        color=TEXT_PRIMARY,
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=CARD_COLOR, edgecolor=ACCENT_EMERALD, lw=1.0),
    )
    ax1.set_xlabel("True Underlying Buy Now Selection Rate (%)", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_ylabel("Posterior Probability Density", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_title("Pass 5: Bayesian Rate Distribution (Safari vs Other)", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper right")

    # Panel B: Sequential peeking trajectory (log-scale p-value).
    traj = pd.DataFrame(results["pass_7_resampling_power"]["daily_trajectory"])
    _style_axis(ax2)
    x_t = np.arange(len(traj))
    ax2.plot(x_t, traj["cumulative_fisher_p"], color=ACCENT_SKY, lw=2.2, marker="o", ms=3.8, label="Cumulative Fisher p-value")
    ax2.axhline(0.05, color=ACCENT_AMBER, ls="--", lw=1.4, label="alpha = 0.05 threshold")
    ax2.axhline(0.001, color=ACCENT_EMERALD, ls=":", lw=1.3, label="alpha = 0.001 (strict)")
    ax2.set_yscale("log")
    ax2.set_xticks(x_t[::5])
    ax2.set_xticklabels([d[5:] for d in traj["date"].iloc[::5]], color=TEXT_MUTED, fontsize=8.5)
    ax2.set_xlabel("Date (August 2026, IST)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_ylabel("Cumulative Fisher Exact p-value (log scale)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_title("Pass 7: Daily Fisher p-value Across August 2026", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="lower left")

    fig.suptitle("ShopSphere Uncertainty Check: Bayesian Range vs Daily p-value", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = output_dir / "03_bayesian_posterior_and_sequential_peeking.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def plot_chart_4_ml_leakage_and_denominator(
    results: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Chart 4: 5-fold CV ML Benchmark (with Leakage Trap) + Missing-Denominator Sensitivity Heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel A: ML Benchmark bars.
    bench = pd.DataFrame(results["pass_6_ml_leakage"]["benchmark_table"]).iloc[::-1]
    _style_axis(ax1)
    y_m = np.arange(len(bench))
    bar_colors = [
        ACCENT_ROSE if "LEAKED" in name else (ACCENT_EMERALD if "L2, pre-click" in name else ACCENT_SKY)
        for name in bench["model"]
    ]
    bars = ax1.barh(y_m, bench["oof_roc_auc"], color=bar_colors, height=0.55)
    ax1.axvline(0.50, color=ACCENT_SLATE, ls="--", lw=1.2, label="Random Chance (0.50)")

    for idx, val in enumerate(bench["oof_roc_auc"]):
        ax1.text(val + 0.012, idx, f"{val:.4f}", va="center", color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold")

    short_labels = [
        name.replace("Logistic Regression", "LogReg").replace("Neural Net MLP", "MLP Neural Net")
        for name in bench["model"]
    ]
    ax1.set_yticks(y_m)
    ax1.set_yticklabels(short_labels, color=TEXT_PRIMARY, fontsize=8.6)
    ax1.set_xlim(0.45, 0.95)
    ax1.set_xlabel("5-Fold Stratified Out-of-Fold ROC-AUC", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_title("Pass 6: Model Comparison & Why request_time Cheats", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.5, loc="upper right")

    # Panel B: Missing-Denominator Sensitivity Matrix (True CTR lift in pp).
    sens = pd.DataFrame(results["pass_8_ux_denominator_bounds"]["denominator_sensitivity_matrix"])
    pivot = sens.pivot(index="control_page_views", columns="treatment_page_views", values="true_lift_pp")

    im = ax2.imshow(pivot.to_numpy(), cmap="RdYlGn", vmin=-10, vmax=10, aspect="auto")
    ax2.set_xticks(np.arange(len(pivot.columns)))
    ax2.set_yticks(np.arange(len(pivot.index)))
    ax2.set_xticklabels([f"{v//1000}k" for v in pivot.columns], color=TEXT_PRIMARY, fontsize=9)
    ax2.set_yticklabels([f"{v//1000}k" for v in pivot.index], color=TEXT_PRIMARY, fontsize=9)
    ax2.set_xlabel("Unknown Treatment Page Views (Denominator)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_ylabel("Unknown Control Page Views (Denominator)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_title("Pass 8: Why Equal Clicks (4,200) Cannot Prove Lift (pp)", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=10)

    for r_idx in range(pivot.shape[0]):
        for c_idx in range(pivot.shape[1]):
            val = pivot.iloc[r_idx, c_idx]
            txt_color = "#0b0d12" if abs(val) < 6.0 else "#f8fafc"
            ax2.text(c_idx, r_idx, f"{val:+.1f}pp", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    cbar.set_label("True CTA Click-Rate Lift (pp)", color=TEXT_MUTED, fontsize=8.8)

    fig.suptitle("ShopSphere ML Check & Missing Page-View Denominator", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = output_dir / "04_ml_benchmark_leakage_and_denominator_bounds.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def plot_chart_5_gpu_training(
    gpu_results_path: Path,
    output_dir: Path,
) -> Path:
    """Chart 5: 4-panel GPU training summary (Hill-Climb, Backprop + Grad Norm, Bandit, Latency)."""
    gpu = json.loads(gpu_results_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel 1: Buy-Now Classifier Hill-Climb (OOF ROC-AUC)
    hc = pd.DataFrame(gpu["track_1_classifier_hill_climb"]["hill_climb_ledger"])
    _style_axis(ax1)
    y_h = np.arange(len(hc))
    colors_h = [ACCENT_EMERALD if i == hc["oof_roc_auc"].idxmax() else ACCENT_SKY for i in range(len(hc))]
    ax1.barh(y_h, hc["oof_roc_auc"], color=colors_h, height=0.58)
    ax1.axvline(0.50, color=ACCENT_SLATE, ls="--", lw=1.1, label="Random (0.50)")
    for idx, val in enumerate(hc["oof_roc_auc"]):
        ax1.text(val + 0.002, idx, f"{val:.4f}", va="center", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold")
    short_steps = [
        s.replace("iter_", "").replace("_", " ").title()
        for s in hc["step"]
    ]
    ax1.set_yticks(y_h)
    ax1.set_yticklabels(short_steps, color=TEXT_PRIMARY, fontsize=8.3)
    ax1.set_xlim(0.48, 0.59)
    ax1.set_xlabel("5-Fold Out-of-Fold ROC-AUC (Strictly Pre-Click)", color=TEXT_MUTED, fontsize=9.2)
    ax1.set_title("Track 1: Buy-Now Classifier Hill-Climb", color=TEXT_PRIMARY, fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # Panel 2: PyTorch Backprop Loss & Gradient L2 Norm (RTX 5070)
    bp = pd.DataFrame(gpu["track_1_classifier_hill_climb"]["pytorch_backprop_history"])
    _style_axis(ax2)
    ax2.plot(bp["epoch"], bp["train_loss"], color=ACCENT_SKY, lw=2.0, label="Train BCE Loss")
    ax2.plot(bp["epoch"], bp["val_loss"], color=ACCENT_EMERALD, lw=2.0, ls="--", label="Val BCE Loss")
    ax2.set_xlabel("Epoch (5-Fold Mean, RTX 5070 CUDA)", color=TEXT_MUTED, fontsize=9.2)
    ax2.set_ylabel("BCE Loss", color=TEXT_MUTED, fontsize=9.2)
    ax2_r = ax2.twinx()
    ax2_r.plot(bp["epoch"], bp["grad_l2_norm"], color=ACCENT_AMBER, lw=1.8, alpha=0.85, label="Grad L2 Norm")
    ax2_r.set_ylabel("Gradient L2 Norm", color=ACCENT_AMBER, fontsize=9.2)
    ax2_r.tick_params(colors=ACCENT_AMBER, labelsize=8.5)
    ax2_r.spines["top"].set_visible(False)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.2, loc="upper right")
    ax2.set_title("Track 1: PyTorch Backprop Loss & Gradient Norm", color=TEXT_PRIMARY, fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # Panel 3: Online A/B Contextual Bandit Cumulative Net Utility
    curves = gpu["track_2_contextual_bandit"]["cumulative_curves"]
    _style_axis(ax3)
    steps = curves["steps"]
    ax3.plot(steps, curves["static_treatment"], color=ACCENT_SLATE, lw=2.0, label="Static 100% Buy Now")
    ax3.plot(steps, curves["linucb"], color=ACCENT_EMERALD, lw=2.2, label="LinUCB Bandit")
    ax3.plot(steps, curves["thompson_sampling"], color=ACCENT_SKY, lw=2.0, label="Thompson Sampling")
    ax3.plot(steps, curves["neural_bandit"], color=ACCENT_AMBER, lw=1.9, label="PyTorch Neural Bandit")
    ax3.set_xlabel("Visitor Arrival Step (Chronological)", color=TEXT_MUTED, fontsize=9.2)
    ax3.set_ylabel("Cumulative Net Utility (Clicks - Latency Cost)", color=TEXT_MUTED, fontsize=9.2)
    ax3.set_title("Track 2: Online A/B Bandit Policy Curves", color=TEXT_PRIMARY, fontsize=11.2, fontweight="bold", loc="left", pad=8)
    ax3.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.2, loc="upper left")

    # Panel 4: Server Latency Regression MAE (ms)
    reg = pd.DataFrame(gpu["track_3_latency_predictor"]["latency_regression_benchmark"]).iloc[::-1]
    _style_axis(ax4)
    y_r = np.arange(len(reg))
    colors_r = [ACCENT_EMERALD if i == reg["oof_mae_ms"].idxmin() else ACCENT_SKY for i in reg.index]
    ax4.barh(y_r, reg["oof_mae_ms"], color=colors_r, height=0.52)
    for idx, (_, row) in enumerate(reg.iterrows()):
        ax4.text(row["oof_mae_ms"] + 0.4, idx, f"{row['oof_mae_ms']:.2f}ms (R2={row['oof_r2_log']:.3f})", va="center", color=TEXT_PRIMARY, fontsize=8.4)
    ax4.set_yticks(y_r)
    ax4.set_yticklabels(reg["model"], color=TEXT_PRIMARY, fontsize=8.5)
    ax4.set_xlim(0, 62)
    ax4.set_xlabel("5-Fold Out-of-Fold MAE (milliseconds, lower is better)", color=TEXT_MUTED, fontsize=9.2)
    ax4.set_title("Track 3: Server Latency Predictor (10,000 Requests)", color=TEXT_PRIMARY, fontsize=11.2, fontweight="bold", loc="left", pad=8)

    gpu_name = gpu["hardware"]["gpu_name"]
    elapsed = gpu["hardware"]["elapsed_seconds"]
    fig.suptitle(f"ChaosForce {gpu_name}: All-3 GPU Training & Backpropagation Results ({elapsed}s)", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "05_gpu_training_results.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def plot_chart_6_grokking_and_frontier(
    results_path: Path,
    output_dir: Path,
) -> Path:
    """Chart 6: 1,200-epoch Grokking Stress Test + Bandit Latency-Cost Frontier."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    grok = data["grokking_stress_test"]
    frontier = pd.DataFrame(data["bandit_cost_frontier"]["frontier"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel 1: 1,200-epoch Grokking Stress Test (Train vs Val AUC)
    h_std = pd.DataFrame(grok["histories"]["wd_0.01_standard"])
    h_heavy = pd.DataFrame(grok["histories"]["wd_0.15_heavy_grokking"])
    _style_axis(ax1)
    ax1.plot(h_std["epoch"], h_std["train_auc"], color=ACCENT_SLATE, lw=1.8, ls=":", label="Train AUC (wd=0.01)")
    ax1.plot(h_heavy["epoch"], h_heavy["train_auc"], color=ACCENT_SKY, lw=2.0, label="Train AUC (wd=0.15)")
    ax1.plot(h_std["epoch"], h_std["val_auc"], color=ACCENT_AMBER, lw=2.0, label="Val AUC (wd=0.01)")
    ax1.plot(h_heavy["epoch"], h_heavy["val_auc"], color=ACCENT_ROSE, lw=2.2, label="Val AUC (wd=0.15, heavy)")
    ax1.axhline(grok["oracle_bayes_val_auc"], color=ACCENT_EMERALD, ls="--", lw=1.3, label=f"Segment Oracle Ceiling ({grok['oracle_bayes_val_auc']:.3f})")
    ax1.axhline(0.50, color="#475569", ls=":", lw=1.0)
    ax1.set_ylim(0.44, 1.04)
    ax1.set_xlabel("Epoch (Full-Batch AdamW on RTX 5070)", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_ylabel("ROC-AUC", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_title("1,200-Epoch Grokking Test: Memorization Without Grokking", color=TEXT_PRIMARY, fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax1.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.0, loc="center right")

    # Panel 2: Bandit Cost-Sensitivity Frontier
    _style_axis(ax2)
    ax2.plot(frontier["lambda_penalty"], frontier["static_treatment"], color=ACCENT_ROSE, lw=2.2, marker="o", ms=5, label="Static 100% Buy Now")
    ax2.plot(frontier["lambda_penalty"], frontier["thompson_sampling"], color=ACCENT_EMERALD, lw=2.4, marker="o", ms=5.5, label="Thompson Sampling (OS x Browser)")
    ax2.plot(frontier["lambda_penalty"], frontier["linucb"], color=ACCENT_SKY, lw=2.1, marker="s", ms=4.5, label="LinUCB Bandit")
    ax2.axhline(0.0, color=ACCENT_SLATE, ls="--", lw=1.2, label="Static Control (0.0)")
    ax2.axvline(1.0, color=ACCENT_AMBER, ls=":", lw=1.4)
    ax2.text(1.06, 95, "Crossover (lambda >= 0.5)\nTS beats Static 5.3x at lambda=1.0", color=ACCENT_AMBER, fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.35", facecolor=CARD_COLOR, edgecolor=ACCENT_AMBER, lw=0.9))
    ax2.set_xlabel("Latency Penalty Weight (lambda per second > 100ms)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_ylabel("Total Net Utility (Buy Now Clicks - Latency Cost)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_title("Bandit Cost Frontier: When Selective Targeting Wins", color=TEXT_PRIMARY, fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax2.legend(facecolor=CARD_COLOR, edgecolor="#2a2f3a", labelcolor=TEXT_PRIMARY, fontsize=8.2, loc="lower left")

    fig.suptitle("Why Grokking Fails on Stochastic Clicks & When Bandits Beat Static A/B", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = output_dir / "06_grokking_and_bandit_frontier.png"
    plt.savefig(out_path, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    return out_path


def generate_all_charts(
    datasets: ExperimentDatasets | None = None,
    results: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate all 4 publication-grade charts and return their file paths."""
    ds = datasets or load_experiment_datasets()
    res = results or run_all_passes()
    target_dir = output_dir or (PROJECT_ROOT / "outputs" / "charts")
    target_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_chart_1_causal_and_shrinkage(res, target_dir),
        plot_chart_2_sre_latency(ds, res, target_dir),
        plot_chart_3_bayesian_and_peeking(res, target_dir),
        plot_chart_4_ml_leakage_and_denominator(res, target_dir),
    ]


if __name__ == "__main__":
    paths = generate_all_charts()
    for p in paths:
        print("Generated:", p)
