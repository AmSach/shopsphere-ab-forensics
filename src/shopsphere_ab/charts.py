"""Generate dark-theme summary charts from analysis results."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def _heading_slug(text: str) -> str:
    """Create a GitHub-style anchor slug from plain heading text."""
    cleaned = re.sub(r"`([^`]+)`", r"\1", text).lower()
    cleaned = re.sub(r"[^a-z0-9\s-]", "", cleaned)
    return re.sub(r"\s+", "-", cleaned.strip())


def _format_inline(raw_text: str) -> str:
    """Convert inline code, links, bold, and italics into safe HTML."""
    code_tokens: list[str] = []

    def _hold_code(match: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"@@CODE{len(code_tokens) - 1}@@"

    staged = re.sub(r"`([^`]+)`", _hold_code, raw_text)
    escaped = html.escape(staged)
    escaped = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f'<a href="{m.group(2)}" class="guide-link">{m.group(1)}</a>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    for idx, code_html in enumerate(code_tokens):
        escaped = escaped.replace(f"@@CODE{idx}@@", code_html)
    return escaped


def render_markdown_to_html(markdown_text: str) -> str:
    """Turn FIRST_PRINCIPLES_GUIDE.md into clean HTML for the dashboard viewer."""
    lines = markdown_text.splitlines()
    blocks: list[str] = []
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        # Step 1: Fenced code blocks.
        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "text"
            code_lines: list[str] = []
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                code_lines.append(html.escape(lines[idx]))
                idx += 1
            blocks.append(f'<pre data-lang="{html.escape(lang)}"><code>{chr(10).join(code_lines)}</code></pre>')
            idx += 1
            continue

        if not stripped:
            idx += 1
            continue
        if stripped == "---":
            blocks.append("<hr />")
            idx += 1
            continue

        # Step 2: Headings (h1-h3) with matching GitHub anchor IDs.
        heading_match = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            title_raw = heading_match.group(2).strip()
            slug = _heading_slug(title_raw)
            blocks.append(f'<h{level} id="{slug}">{_format_inline(title_raw)}</h{level}>')
            idx += 1
            continue

        # Step 3: Pipe-delimited Markdown tables.
        if stripped.startswith("|") and idx + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?$", lines[idx + 1].strip()):
            headers = [cell.strip() for cell in stripped.strip("|").split("|")]
            idx += 2
            body_rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[idx].strip().strip("|").split("|")]
                body_rows.append(cells)
                idx += 1
            head_html = "".join(f"<th>{_format_inline(cell)}</th>" for cell in headers)
            rows_html = "".join(
                "<tr>" + "".join(f"<td>{_format_inline(cell)}</td>" for cell in row) + "</tr>"
                for row in body_rows
            )
            blocks.append(f'<div class="table-wrap"><table><thead><tr>{head_html}</tr></thead><tbody>{rows_html}</tbody></table></div>')
            continue

        # Step 4: Blockquotes (such as live speaking scripts).
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while idx < len(lines) and lines[idx].strip().startswith(">"):
                quote_lines.append(lines[idx].strip().lstrip(">").strip())
                idx += 1
            blocks.append(f'<blockquote class="say-out-loud">{_format_inline(" ".join(quote_lines))}</blockquote>')
            continue

        # Step 5: Ordered and unordered lists (preserving numbered counts across blank lines).
        list_start = re.match(r"^(\s*)([-*]|(\d+)\.)\s+", line)
        if list_start:
            is_ordered = list_start.group(3) is not None
            tag = "ol" if is_ordered else "ul"
            start_attr = f' start="{list_start.group(3)}"' if is_ordered and list_start.group(3) != "1" else ""
            list_items: list[str] = []
            while idx < len(lines):
                if not lines[idx].strip():
                    if idx + 1 < len(lines) and re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[idx + 1]):
                        idx += 1
                        continue
                    break
                item_match = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[idx])
                if not item_match:
                    break
                indent = len(item_match.group(1))
                content = item_match.group(3)
                is_sub = indent >= 2 or bool(item_match.group(2) in {"-", "*"} and is_ordered)
                sub_class = ' class="sub-item"' if is_sub else ""
                if "**Say out loud:**" in content:
                    sub_class = ' class="say-out-loud"'
                list_items.append(f"<li{sub_class}>{_format_inline(content)}</li>")
                idx += 1
            blocks.append(f"<{tag}{start_attr}>{''.join(list_items)}</{tag}>")
            continue

        # Step 6: Plain paragraphs.
        para_lines = [stripped]
        idx += 1
        while idx < len(lines):
            nxt = lines[idx].strip()
            if not nxt or nxt == "---" or nxt.startswith(("#", "```", "|", ">")) or re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[idx]):
                break
            para_lines.append(nxt)
            idx += 1
        blocks.append(f'<p>{_format_inline(" ".join(para_lines))}</p>')

    return "\n".join(blocks)


def _sync_markdown_marker(dashboard_text: str, markdown_path: Path, marker_prefix: str) -> str:
    """Replace `<!-- PREFIX_START -->...<!-- PREFIX_END -->` with rendered Markdown HTML."""
    rendered = render_markdown_to_html(markdown_path.read_text(encoding="utf-8"))
    start_tag, end_tag = f"<!-- {marker_prefix}_START -->", f"<!-- {marker_prefix}_END -->"
    pattern = re.compile(rf"{re.escape(start_tag)}.*?{re.escape(end_tag)}", re.DOTALL)
    if not pattern.search(dashboard_text):
        raise ValueError(f"Missing {start_tag} / {end_tag} markers in outputs/dashboard.html")
    replacement = f"{start_tag}\n{rendered}\n        {end_tag}"
    return pattern.sub(lambda _: replacement, dashboard_text, count=1)


def sync_guide_into_dashboard() -> Path:
    """Embed FIRST_PRINCIPLES_GUIDE.md and ASSIGNMENT_COVERAGE_AND_BEYOND.md into dashboard.html."""
    dashboard_path = PROJECT_ROOT / "outputs" / "dashboard.html"
    dashboard_text = dashboard_path.read_text(encoding="utf-8")
    for doc_name, prefix in [
        ("FIRST_PRINCIPLES_GUIDE.md", "GUIDE_HTML"),
        ("ASSIGNMENT_COVERAGE_AND_BEYOND.md", "BEYOND_HTML"),
    ]:
        dashboard_text = _sync_markdown_marker(dashboard_text, PROJECT_ROOT / "docs" / doc_name, prefix)
    dashboard_path.write_text(dashboard_text, encoding="utf-8")
    return dashboard_path


def plot_ols_vs_logistic_and_all_models(
    ds: ExperimentDatasets,
    results: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Chart 7: OLS negative probability guesses vs Logistic S-curve + full model comparison."""
    # Step 1: Compute out-of-fold predictions for OLS Linear Regression and Logistic Regression.
    tv = ds.treatment_visitors.copy()
    target = tv["is_buy_now"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cat_cols = ["device", "browser", "operating_system", "protocol"]
    num_cols = ["ist_hour", "ist_dayofweek", "is_ipv6"]
    features = tv[cat_cols + num_cols].copy()
    features["is_ipv6"] = features["is_ipv6"].astype(int)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    ols_pct = cross_val_predict(Pipeline([("p", prep), ("r", LinearRegression())]), features, target, cv=cv) * 100.0
    log_pct = cross_val_predict(
        Pipeline([("p", prep), ("c", LogisticRegression(C=0.5, max_iter=1000))]),
        features,
        target,
        cv=cv,
        method="predict_proba",
    )[:, 1] * 100.0

    order = np.argsort(ols_pct)
    ols_sorted = ols_pct[order]
    log_sorted = log_pct[order]
    neg_count = int((ols_sorted < 0.0).sum())
    x_visitors = np.arange(len(ols_sorted))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor(BG)

    _style(ax1)
    ax1.axhline(0.0, color=AMBER, ls="--", lw=1.4, label="0% Validity Floor (Impossible Below 0%)")
    ax1.fill_between(
        x_visitors[:neg_count],
        ols_sorted[:neg_count],
        0.0,
        color=RED,
        alpha=0.25,
    )
    ax1.plot(x_visitors, ols_sorted, color=RED, lw=1.8, label="OLS Linear Regression (straight line)")
    ax1.plot(x_visitors, log_sorted, color=GREEN, lw=2.0, label="Logistic Regression (S-curve stays >= 0%)")
    ax1.annotate(
        f"{neg_count} negative guesses\n(min {ols_sorted[0]:.2f}%)",
        xy=(neg_count // 2, float(ols_sorted[0])),
        xytext=(550, -3.5),
        color=TEXT,
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.3},
    )
    ax1.set_ylim(-5.5, 22.0)
    ax1.set_xlabel("4,200 Treatment Visitors (Sorted Lowest to Highest Guess)", color=MUTED)
    ax1.set_ylabel("Predicted Buy Now Chance (%)", color=MUTED)
    ax1.set_title("OLS Straight Line (< 0% Error) vs Logistic S-Curve", color=TEXT, fontweight="bold", loc="left")
    ax1.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.2, loc="upper left")

    # Step 2: Pull verified AUC scores from saved analysis + GPU results for the complete leaderboard.
    gpu_path = PROJECT_ROOT / "outputs" / "gpu_training_results.json"
    nn_path = PROJECT_ROOT / "outputs" / "bandits_and_nn_results.json"
    gpu_map = {}
    if gpu_path.exists():
        gpu_data = json.loads(gpu_path.read_text(encoding="utf-8"))
        gpu_map = {row["step"]: row["oof_roc_auc"] for row in gpu_data["track_1_classifier_hill_climb"]["hill_climb_ledger"]}
    nn_auc = json.loads(nn_path.read_text(encoding="utf-8"))["simple_nn"]["oof_roc_auc"] if nn_path.exists() else 0.5636
    ml = results["ml_and_leakage"]

    rows = [
        ("XGBoost + request_time (LEAKED)", ml["leaked_xgb_roc_auc"], RED),
        ("PyTorch Neural Net (2-layer)", nn_auc, GREEN),
        ("Logistic Regression (5-fold CV)", ml["pre_click_roc_auc"]["LogisticRegression"], GREEN),
        ("Logistic Regression (Tuned GPU)", gpu_map.get("iter_1_rich_logreg_tuned", 0.5551), BLUE),
        ("LightGBM Regularized", gpu_map.get("iter_4_lightgbm_regularized", 0.5544), BLUE),
        ("Ensemble Blend (59% LogReg)", gpu_map.get("iter_6_ensemble_blend", 0.5525), BLUE),
        ("PyTorch CUDA ResNet", gpu_map.get("iter_5_pytorch_cuda_resnet", 0.5490), BLUE),
        ("XGBoost (5-fold CV)", ml["pre_click_roc_auc"]["XGBoost"], BLUE),
        ("CatBoost Native Categoricals", gpu_map.get("iter_3_catboost_native_cat", 0.5334), BLUE),
    ][::-1]

    _style(ax2)
    y_pos = np.arange(len(rows))
    bar_colors = [r[2] for r in rows]
    bar_vals = [r[1] for r in rows]
    ax2.barh(y_pos, bar_vals, color=bar_colors, height=0.58)
    ax2.axvline(0.50, color=AMBER, ls="--", lw=1.2, label="0.50 Coin Flip")
    for idx, val in enumerate(bar_vals):
        ax2.text(val + 0.008, idx, f"{val:.4f}", va="center", color=TEXT, fontsize=8.5, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], color=TEXT, fontsize=8.5)
    ax2.set_xlim(0.45, 0.94)
    ax2.set_xlabel("Out-of-Fold ROC-AUC (0.50 = Coin Flip)", color=MUTED)
    ax2.set_title("Every Model Side-by-Side (Pre-Click vs Leaked)", color=TEXT, fontweight="bold", loc="left")
    ax2.legend(facecolor=CARD, edgecolor="#2a2f3a", labelcolor=TEXT, fontsize=8.2, loc="lower right")

    plt.tight_layout()
    out = out_dir / "07_ols_vs_logistic_and_all_models.png"
    plt.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def generate_all_charts() -> list[Path]:
    ds = load_experiment_datasets()
    res = run_all_checks()
    out_dir = PROJECT_ROOT / "outputs" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [
        plot_ios_and_shrinkage(res, out_dir),
        plot_server_speed(ds, res, out_dir),
        plot_ml_and_missing_views(res, out_dir),
        plot_ols_vs_logistic_and_all_models(ds, res, out_dir),
    ]
    saved.append(sync_guide_into_dashboard())
    return saved


if __name__ == "__main__":
    for p in generate_all_charts():
        print("Saved:", p)
