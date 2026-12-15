"""Generate dark-theme summary charts from analysis results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from shopsphere_ab.analysis import run_all_checks
from shopsphere_ab.parser import PROJECT_ROOT, ExperimentDatasets, load_experiment_datasets

BG = "#0b0d12"
CARD = "#131722"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
GRID = "#1e293b"
GREEN = "#10b981"
BLUE = "#38bdf8"
AMBER = "#f59e0b"
RED = "#f43f5e"
GRAY = "#64748b"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#2a2f3a")
    ax.grid(color=GRID, linestyle=":", linewidth=0.8, alpha=0.75)


def plot_ios_and_shrinkage(results: dict[str, Any], out_dir: Path) -> Path:
    """Chart 1: Same-phone iOS check + small-group shrinkage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=180)
    fig.patch.set_facecolor(BG)

    seg_df = pd.DataFrame(results["repeats_and_ios"]["segments"])
    major = seg_df[seg_df["visitors"] >= 50].copy()
    major["label"] = major["operating_system"] + " " + major["device"] + " " + major["browser"] + " (n=" + major["visitors"].astype(str) + ")"
    major = major.sort_values("rate_pct", ascending=True)

    _style(ax1)
    y_pos = np.arange(len(major))
    colors = [
        GREEN if (r["operating_system"] == "iOS" and r["browser"] == "safari")
        else (BLUE if (r["operating_system"] == "iOS" and r["browser"] == "chrome")
        else (RED if (r["operating_system"] == "Windows" and r["browser"] == "chrome") else GRAY))
        for _, r in major.iterrows()
    ]
    ax1.errorbar(major["rate_pct"], y_pos, xerr=[major["rate_pct"] - major["wilson_low_pct"], major["wilson_high_pct"] - major["rate_pct"]], fmt="none", ecolor="#475569", elinewidth=1.6, capsize=3.5)
    ax1.scatter(major["rate_pct"], y_pos, color=colors, s=64, zorder=4, edgecolor=BG)
    ax1.axvline(5.0, color=AMBER, ls="--", lw=1.2, label="Overall Mean (5.00%)")
    for idx, (_, row) in enumerate(major.iterrows()):
        ax1.text(row["wilson_high_pct"] + 0.45, idx, f"{row['rate_pct']:.2f}%", color=TEXT, va="center", fontsize=8.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(major["label"], color=TEXT, fontsize=8.5)
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel("Buy Now Rate (%) with 95% Wilson CI", color=MUTED)
    ax1.set_title("iPhone Safari vs Chrome & OS Splits", color=TEXT, fontweight="bold", loc="left")
    ax1.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.5, loc="lower right")

    eb_df = pd.DataFrame(results["bayesian"]["shrunk_segments"]).head(10).iloc[::-1]
    _style(ax2)
    y_eb = np.arange(len(eb_df))
    ax2.hlines(y_eb, eb_df["raw_rate_pct"], eb_df["shrunk_pct"], color="#475569", lw=1.8)
    ax2.scatter(eb_df["raw_rate_pct"], y_eb, color=GRAY, s=50, label="Raw Rate (%)")
    ax2.scatter(eb_df["shrunk_pct"], y_eb, color=BLUE, s=60, label="Adjusted Rate (%)")
    ax2.axvline(5.0, color=AMBER, ls="--", lw=1.2)
    ax2.set_yticks(y_eb)
    ax2.set_yticklabels(eb_df["segment"] + " (n=" + eb_df["visitors"].astype(str) + ")", color=TEXT, fontsize=8.5)
    ax2.set_xlim(-0.5, 17.5)
    ax2.set_xlabel("Buy Now Rate (%): Raw vs Pulled Toward 5%", color=MUTED)
    ax2.set_title("Adjusting Tiny Browser Groups", color=TEXT, fontweight="bold", loc="left")
    ax2.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.5, loc="lower right")

    plt.tight_layout()
    out = out_dir / "01_causal_within_ios_and_eb_shrinkage.png"
    plt.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_server_speed(ds: ExperimentDatasets, results: dict[str, Any], out_dir: Path) -> Path:
    """Chart 2: Buy Now endpoint latency + daily >500ms slow spikes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor(BG)

    lat = results["server_speed"]["endpoint_latency"]
    groups = ["control|add_to_cart", "treatment|add_to_cart", "treatment|buy_now"]
    labels = ["Control\nAdd to Cart", "Treatment\nAdd to Cart", "Treatment\nBuy Now"]
    medians = [lat[g]["median_s"] * 1000 for g in groups]
    p95s = [lat[g]["p95_s"] * 1000 for g in groups]

    _style(ax1)
    x = np.arange(len(groups))
    b1 = ax1.bar(x - 0.17, medians, 0.34, color=[GRAY, BLUE, RED], label="Median (ms)")
    b2 = ax1.bar(x + 0.17, p95s, 0.34, color=[GRAY, BLUE, RED], alpha=0.45, edgecolor=TEXT, label="P95 (ms)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"{b.get_height():.0f}ms", ha="center", color=TEXT, fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=TEXT)
    ax1.set_ylim(0, 315)
    ax1.set_ylabel("Response Time (ms)", color=MUTED)
    ax1.set_title("Buy Now Is 1.94x Slower at Median", color=TEXT, fontweight="bold", loc="left")
    ax1.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.5)

    slow = ds.combined_clicks[ds.combined_clicks["request_time"] > 0.5]
    daily = slow.groupby(["ist_date", "variant"]).size().unstack(fill_value=0).sort_index()
    days = [str(d)[5:] for d in daily.index]
    _style(ax2)
    xd = np.arange(len(days))
    ax2.plot(xd, daily.get("control", 0), color=GRAY, lw=2, marker="o", ms=4, label="Control (53)")
    ax2.plot(xd, daily.get("treatment", 0), color=RED, lw=2.2, marker="o", ms=4.5, label="Treatment (106)")
    ax2.set_xticks(xd[::4])
    ax2.set_xticklabels(days[::4], color=MUTED)
    ax2.set_ylabel("Daily Requests > 500ms", color=MUTED)
    ax2.set_title("Slow Requests Doubled in Treatment", color=TEXT, fontweight="bold", loc="left")
    ax2.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "02_sre_endpoint_latency_forensics.png"
    plt.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_ml_and_missing_views(results: dict[str, Any], out_dir: Path) -> Path:
    """Chart 4: Pre-click ML vs leaked request_time + missing page-view heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    fig.patch.set_facecolor(BG)

    ml = results["ml_and_leakage"]
    names = ["LogisticRegression", "XGBoost", "XGBoost + request_time (LEAKED)"]
    vals = [ml["pre_click_roc_auc"]["LogisticRegression"], ml["pre_click_roc_auc"]["XGBoost"], ml["leaked_xgb_roc_auc"]]
    _style(ax1)
    y = np.arange(len(names))
    ax1.barh(y, vals, color=[GREEN, BLUE, RED], height=0.5)
    ax1.axvline(0.50, color=GRAY, ls="--", lw=1.2)
    for i, v in enumerate(vals):
        ax1.text(v + 0.01, i, f"{v:.4f}", va="center", color=TEXT, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, color=TEXT)
    ax1.set_xlim(0.45, 0.95)
    ax1.set_xlabel("5-Fold Out-of-Fold ROC-AUC", color=MUTED)
    ax1.set_title("Honest ML vs Leaking Server Speed", color=TEXT, fontweight="bold", loc="left")

    grid = pd.DataFrame(results["missing_page_view_grid"]).pivot(index="control_views", columns="treatment_views", values="true_lift_pp")
    im = ax2.imshow(grid.to_numpy(), cmap="RdYlGn", vmin=-10, vmax=10, aspect="auto")
    ax2.set_xticks(np.arange(len(grid.columns)))
    ax2.set_yticks(np.arange(len(grid.index)))
    ax2.set_xticklabels([f"{v//1000}k" for v in grid.columns], color=TEXT)
    ax2.set_yticklabels([f"{v//1000}k" for v in grid.index], color=TEXT)
    ax2.set_xlabel("Unknown Treatment Views", color=MUTED)
    ax2.set_ylabel("Unknown Control Views", color=MUTED)
    ax2.set_title("True Lift (pp) Across Unknown Views", color=TEXT, fontweight="bold", loc="left")
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            val = grid.iloc[r, c]
            ax2.text(c, r, f"{val:+.1f}pp", ha="center", va="center", color="#0b0d12" if abs(val) < 6 else TEXT, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = out_dir / "04_ml_benchmark_leakage_and_denominator_bounds.png"
    plt.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def generate_all_charts() -> list[Path]:
    ds = load_experiment_datasets()
    res = run_all_checks()
    out_dir = PROJECT_ROOT / "outputs" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_ios_and_shrinkage(res, out_dir),
        plot_server_speed(ds, res, out_dir),
        plot_ml_and_missing_views(res, out_dir),
    ]


if __name__ == "__main__":
    for p in generate_all_charts():
        print("Saved:", p)
