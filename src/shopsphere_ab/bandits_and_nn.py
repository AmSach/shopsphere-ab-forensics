"""Simple PyTorch neural net, Thompson Sampling bandit sweep, and server speed predictor."""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from shopsphere_ab.parser import PROJECT_ROOT, load_experiment_datasets

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_pre_click_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw visitor columns into clean pre-click numbers and text categories."""
    feat = pd.DataFrame(index=df.index)
    for col in ["device", "browser", "operating_system", "protocol"]:
        feat[col] = df[col].astype(str)
    feat["os_x_browser"] = feat["operating_system"] + "|" + feat["browser"]

    # Put hour on a 24h clock circle so 23:00 sits next to 00:00.
    hour = df["ist_hour"].astype(float)
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["is_weekend"] = (df["ist_dayofweek"] >= 5).astype(float)
    feat["is_ipv6"] = df["is_ipv6"].astype(float)
    return feat


def train_simple_nn(treatment_visitors: pd.DataFrame, epochs: int = 80, seed: int = 42) -> dict[str, Any]:
    """Train a tiny 2-layer PyTorch net across 5 folds using standard backpropagation."""
    feat = build_pre_click_features(treatment_visitors)
    y = treatment_visitors["is_buy_now"].astype(np.float32).to_numpy()
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["device", "browser", "operating_system", "protocol", "os_x_browser"]),
        ("num", StandardScaler(), ["hour_sin", "hour_cos", "is_weekend", "is_ipv6"]),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)

    for fold, (tr, va) in enumerate(cv.split(feat, y)):
        torch.manual_seed(seed + fold)
        x_tr = torch.tensor(prep.fit_transform(feat.iloc[tr]), dtype=torch.float32, device=DEVICE)
        y_tr = torch.tensor(y[tr], dtype=torch.float32, device=DEVICE)
        x_va = torch.tensor(prep.transform(feat.iloc[va]), dtype=torch.float32, device=DEVICE)

        model = nn.Sequential(nn.Linear(x_tr.shape[1], 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()

        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            loss = loss_fn(model(x_tr).squeeze(-1), y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            oof[va] = torch.sigmoid(model(x_va).squeeze(-1)).cpu().numpy()

    return {"device": str(DEVICE), "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4)}


def run_bandit_sweep(treatment_visitors: pd.DataFrame) -> list[dict[str, Any]]:
    """Run Thompson Sampling across latency penalties lambda=0.0..3.0."""
    tv = treatment_visitors.sort_values("timestamp").reset_index(drop=True)
    segs = (tv["operating_system"] + "|" + tv["browser"]).to_numpy()
    buy_now = tv["is_buy_now"].astype(float).to_numpy()
    extra_lat = np.maximum(0.0, tv["request_time"].to_numpy() - 0.10)

    rows = []
    for lam in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        # Exact formula (Bandit Net Utility):
        # For each visitor shown Buy Now: reward = buy_now (1 or 0) - lambda * max(0, request_time - 0.10)
        rewards = buy_now - lam * extra_lat
        rng, stats, ts_total, shows = np.random.default_rng(42), {}, 0.0, 0
        for seg, r in zip(segs, rewards):
            cnt, tot = stats.get(seg, (1.0, 0.0))
            if rng.normal(tot / cnt, 0.35 / np.sqrt(cnt)) > 0.0:
                shows += 1
                ts_total += r
                stats[seg] = (cnt + 1.0, tot + r)
        rows.append({
            "lambda_penalty": lam,
            "static_100_utility": round(float(rewards.sum()), 2),
            "thompson_sampling_utility": round(float(ts_total), 2),
            "ts_show_rate_pct": round((shows / len(tv)) * 100.0, 2),
        })
    return rows


def predict_server_latency(combined_clicks: pd.DataFrame) -> list[dict[str, Any]]:
    """Predict request_time (ms) across all 10,000 clicks using Ridge vs XGBoost."""
    feat = build_pre_click_features(combined_clicks)
    feat["variant"] = combined_clicks["variant"].astype(str)
    feat["cta"] = combined_clicks["cta"].astype(str)
    feat["status_code"] = combined_clicks["status"].astype(str)

    cat_cols = ["device", "browser", "operating_system", "protocol", "os_x_browser", "variant", "cta", "status_code"]
    num_cols = ["hour_sin", "hour_cos", "is_weekend", "is_ipv6"]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    y_log = np.log1p(combined_clicks["request_time"].to_numpy(dtype=np.float64))
    y_ms = combined_clicks["request_time"].to_numpy(dtype=np.float64) * 1000.0
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for name, reg in [
        ("Ridge", Ridge(alpha=10.0)),
        ("XGBoost", XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)),
    ]:
        oof_log = np.zeros(len(feat))
        for tr, va in kf.split(feat):
            x_tr = prep.fit_transform(feat.iloc[tr])
            x_va = prep.transform(feat.iloc[va])
            oof_log[va] = reg.fit(x_tr, y_log[tr]).predict(x_va)
        pred_ms = np.expm1(np.clip(oof_log, 0.0, 3.0)) * 1000.0
        results.append({"model": name, "oof_mae_ms": round(float(mean_absolute_error(y_ms, pred_ms)), 2)})
    return results


def main() -> dict[str, Any]:
    datasets = load_experiment_datasets()
    payload = {
        "simple_nn": train_simple_nn(datasets.treatment_visitors),
        "bandit_sweep": run_bandit_sweep(datasets.treatment_visitors),
        "latency_models": predict_server_latency(datasets.combined_clicks),
    }
    out_path = PROJECT_ROOT / "outputs" / "bandits_and_nn_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
