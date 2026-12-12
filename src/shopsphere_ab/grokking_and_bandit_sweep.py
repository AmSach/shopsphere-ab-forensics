"""Grokking Stress Test (1,200 epochs on RTX 5070) + Bandit Latency-Cost Frontier."""

from __future__ import annotations

import gc
import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shopsphere_ab.parser import PROJECT_ROOT, load_experiment_datasets
from shopsphere_ab.train_gpu_suite import (
    CAT_COLS,
    DEVICE,
    NUM_COLS,
    TabularResNet,
    build_rich_features,
)

warnings.filterwarnings("ignore")


def run_grokking_stress_test(treatment_visitors: pd.DataFrame) -> dict[str, Any]:
    """Train 1,200-epoch TabularResNets with standard vs heavy weight decay on RTX 5070."""
    print("[Grokking] Starting 1,200-epoch stress test on", DEVICE, flush=True)
    rich_df = build_rich_features(treatment_visitors)
    y = treatment_visitors["is_buy_now"].astype(int).to_numpy()

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(splitter.split(rich_df, y))

    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    x_train_np = prep.fit_transform(rich_df.iloc[train_idx])
    x_val_np = prep.transform(rich_df.iloc[val_idx])

    # Empirical Oracle Bayes Ceiling on validation fold using train segment rates
    seg_rates = (
        pd.DataFrame({"seg": rich_df.iloc[train_idx]["os_x_browser"], "y": y[train_idx]})
        .groupby("seg")["y"]
        .mean()
        .to_dict()
    )
    oracle_preds = rich_df.iloc[val_idx]["os_x_browser"].map(seg_rates).fillna(y[train_idx].mean()).to_numpy()
    oracle_val_auc = round(float(roc_auc_score(y[val_idx], oracle_preds)), 4)

    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=DEVICE)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32, device=DEVICE)
    x_val = torch.tensor(x_val_np, dtype=torch.float32, device=DEVICE)
    y_val = torch.tensor(y[val_idx], dtype=torch.float32, device=DEVICE)
    y_train_np = y[train_idx]
    y_val_np = y[val_idx]

    runs: dict[str, list[dict[str, float]]] = {}
    summary: dict[str, dict[str, float]] = {}

    for label, weight_decay in [("wd_0.01_standard", 0.01), ("wd_0.15_heavy_grokking", 0.15)]:
        torch.manual_seed(42)
        model = TabularResNet(x_train_np.shape[1], hidden_dim=128, dropout=0.10).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        history: list[dict[str, float]] = []
        best_val_auc = 0.0
        best_val_loss = float("inf")

        for epoch in range(1, 1201):
            model.train()
            optimizer.zero_grad()
            logits = model(x_train)
            loss = loss_fn(logits, y_train)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0:
                model.eval()
                with torch.no_grad():
                    tr_probs = torch.sigmoid(model(x_train)).cpu().numpy()
                    va_logits = model(x_val)
                    va_loss = float(loss_fn(va_logits, y_val).item())
                    va_probs = torch.sigmoid(va_logits).cpu().numpy()
                    w_norm = float(
                        torch.sqrt(sum(p.detach().pow(2).sum() for p in model.parameters())).item()
                    )

                tr_auc = float(roc_auc_score(y_train_np, tr_probs))
                va_auc = float(roc_auc_score(y_val_np, va_probs))
                best_val_auc = max(best_val_auc, va_auc)
                best_val_loss = min(best_val_loss, va_loss)

                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(float(loss.item()), 5),
                        "val_loss": round(va_loss, 5),
                        "train_auc": round(tr_auc, 4),
                        "val_auc": round(va_auc, 4),
                        "weight_l2_norm": round(w_norm, 3),
                    }
                )

        runs[label] = history
        summary[label] = {
            "final_train_loss": history[-1]["train_loss"],
            "final_val_loss": history[-1]["val_loss"],
            "final_train_auc": history[-1]["train_auc"],
            "final_val_auc": history[-1]["val_auc"],
            "best_val_auc": round(best_val_auc, 4),
            "best_val_loss": round(best_val_loss, 5),
        }
        print(
            f"  -> {label}: final_train_auc={history[-1]['train_auc']:.4f}, "
            f"final_val_auc={history[-1]['val_auc']:.4f}, best_val_auc={best_val_auc:.4f}",
            flush=True,
        )

    return {
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "oracle_bayes_val_auc": oracle_val_auc,
        "summary": summary,
        "histories": runs,
    }


def run_bandit_cost_frontier(treatment_visitors: pd.DataFrame) -> dict[str, Any]:
    """Sweep latency penalty lambda from 0.0 to 3.0 to find where bandits beat Static 100%."""
    print("[Bandit Frontier] Sweeping latency penalty lambda...", flush=True)
    tv = treatment_visitors.sort_values("timestamp").reset_index(drop=True)
    rich_df = build_rich_features(tv)
    segments = rich_df["os_x_browser"].to_numpy()
    n_steps = len(tv)

    excess_latency = np.maximum(0.0, tv["request_time"].to_numpy() - 0.10)
    buy_now_flag = tv["is_buy_now"].astype(float).to_numpy()
    ctx_cols = ["is_mobile_safari", "is_windows_chrome", "is_weekend", "is_late_night", "hour_sin", "hour_cos"]
    x_ctx = np.column_stack([np.ones(n_steps), rich_df[ctx_cols].to_numpy(dtype=np.float64)])
    d = x_ctx.shape[1]

    lambdas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    frontier_rows: list[dict[str, Any]] = []
    crossover_lambda = None

    for lam in lambdas:
        reward_show = buy_now_flag - lam * excess_latency
        static_treat_total = float(reward_show.sum())

        # Thompson Sampling
        rng = np.random.default_rng(42)
        ts_stats: dict[str, list[float]] = {}
        ts_total = 0.0
        ts_shows = 0
        for t in range(n_steps):
            seg = segments[t]
            if seg not in ts_stats:
                ts_stats[seg] = [1.0, 0.0]
            cnt, tot = ts_stats[seg]
            draw = rng.normal(tot / cnt, 0.35 / np.sqrt(cnt))
            if draw > 0.0:
                ts_shows += 1
                r = float(reward_show[t])
                ts_total += r
                ts_stats[seg][0] += 1.0
                ts_stats[seg][1] += r

        # LinUCB
        a_mat = np.eye(d) * 2.0
        b_vec = np.zeros(d)
        lin_total = 0.0
        lin_shows = 0
        for t in range(n_steps):
            x_t = x_ctx[t]
            a_inv = np.linalg.inv(a_mat)
            theta = a_inv @ b_vec
            ucb = float(theta @ x_t + 0.25 * np.sqrt(x_t @ a_inv @ x_t))
            if ucb > 0.0:
                lin_shows += 1
                r = float(reward_show[t])
                lin_total += r
                a_mat += np.outer(x_t, x_t)
                b_vec += r * x_t

        if crossover_lambda is None and (ts_total > static_treat_total or lin_total > static_treat_total):
            crossover_lambda = lam

        frontier_rows.append(
            {
                "lambda_penalty": lam,
                "static_control": 0.0,
                "static_treatment": round(static_treat_total, 2),
                "thompson_sampling": round(ts_total, 2),
                "ts_show_rate_pct": round(ts_shows / n_steps * 100.0, 2),
                "linucb": round(lin_total, 2),
                "linucb_show_rate_pct": round(lin_shows / n_steps * 100.0, 2),
            }
        )
        print(
            f"  -> lambda={lam:.1f}: Static100={static_treat_total:.2f}, TS={ts_total:.2f}, LinUCB={lin_total:.2f}",
            flush=True,
        )

    return {
        "lambdas": lambdas,
        "crossover_lambda": crossover_lambda,
        "frontier": frontier_rows,
    }


def main() -> None:
    t0 = time.time()
    datasets = load_experiment_datasets()
    grok = run_grokking_stress_test(datasets.treatment_visitors)
    frontier = run_bandit_cost_frontier(datasets.treatment_visitors)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "hardware": {
            "device": str(DEVICE),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_seconds": elapsed,
        },
        "grokking_stress_test": grok,
        "bandit_cost_frontier": frontier,
    }

    out_path = PROJECT_ROOT / "outputs" / "grokking_and_bandit_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Finished in {elapsed}s on {payload['hardware']['gpu_name']}", flush=True)


if __name__ == "__main__":
    main()
