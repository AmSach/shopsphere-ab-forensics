"""All-3 GPU Training Suite for ChaosForce (RTX 5070 CUDA):
Track 1: Buy-Now Classifier Hill-Climb (LogReg -> XGBoost CUDA -> CatBoost -> LightGBM -> PyTorch CUDA -> Ensemble)
Track 2: Contextual Bandit / Online A/B Policy Training (Thompson Sampling, LinUCB, PyTorch Neural Bandit)
Track 3: Server Latency & Slow-Spike (>500ms) Predictor (Ridge -> XGBoost CUDA -> CatBoost -> PyTorch CUDA)
"""

from __future__ import annotations

import gc
import json
import re
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from shopsphere_ab.parser import PROJECT_ROOT, load_experiment_datasets

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_browser_major(user_agent: str) -> float:
    """Extract major browser version number from User-Agent string."""
    for pattern in [r"Chrome/(\d+)", r"Version/(\d+)", r"Firefox/(\d+)", r"UCBrowser/(\d+)"]:
        match = re.search(pattern, user_agent)
        if match:
            return float(match.group(1))
    return 0.0


def extract_ip_prefix(ip_address: str) -> str:
    """Extract coarse subnet prefix (first 2 IPv4 octets or IPv6 /32 block)."""
    if ":" in ip_address:
        return ":".join(ip_address.split(":")[:2])
    parts = ip_address.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else ip_address


def build_rich_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create rich pre-click features from raw Nginx fields without any post-click leakage."""
    feat = pd.DataFrame(index=frame.index)
    feat["device"] = frame["device"].astype(str)
    feat["browser"] = frame["browser"].astype(str)
    feat["operating_system"] = frame["operating_system"].astype(str)
    feat["device_model"] = frame["device_model"].astype(str)
    feat["protocol"] = frame["protocol"].astype(str)
    feat["ip_prefix"] = frame["ip"].map(extract_ip_prefix)
    feat["os_x_browser"] = feat["operating_system"] + "|" + feat["browser"]
    feat["device_x_browser"] = feat["device"] + "|" + feat["browser"]

    hour = frame["ist_hour"].astype(float)
    dow = frame["ist_dayofweek"].astype(float)
    day_of_month = pd.to_datetime(frame["ist_date"]).dt.day.astype(float)

    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["day_of_month"] = day_of_month
    feat["is_weekend"] = (dow >= 5).astype(float)
    feat["is_late_night"] = ((hour >= 21) | (hour <= 3)).astype(float)
    feat["is_ipv6"] = frame["is_ipv6"].astype(float)
    feat["browser_major"] = frame["user_agent"].map(extract_browser_major)
    feat["is_mobile_safari"] = frame["is_mobile_safari"].astype(float)
    feat["is_windows_chrome"] = (
        (frame["operating_system"] == "Windows") & (frame["browser"] == "chrome")
    ).astype(float)
    return feat


CAT_COLS = [
    "device",
    "browser",
    "operating_system",
    "device_model",
    "protocol",
    "ip_prefix",
    "os_x_browser",
    "device_x_browser",
]
NUM_COLS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "day_of_month",
    "is_weekend",
    "is_late_night",
    "is_ipv6",
    "browser_major",
    "is_mobile_safari",
    "is_windows_chrome",
]


class TabularResNet(nn.Module):
    """Compact residual MLP with BatchNorm + Dropout for tabular binary/regression tasks."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_layer(x)
        hidden = self.act(hidden + self.res_block(hidden))
        return self.head(hidden).squeeze(-1)


def train_pytorch_cv(
    x_array: np.ndarray,
    y_array: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    task: str = "binary",
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Train TabularResNet on CUDA across CV folds and record backprop loss + gradient norms."""
    oof_preds = np.zeros(len(y_array), dtype=np.float64)
    epoch_train_losses = np.zeros(epochs, dtype=np.float64)
    epoch_val_losses = np.zeros(epochs, dtype=np.float64)
    epoch_grad_norms = np.zeros(epochs, dtype=np.float64)
    n_folds = len(splits)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        torch.manual_seed(seed + fold_idx)
        np.random.seed(seed + fold_idx)

        x_train = torch.tensor(x_array[train_idx], dtype=torch.float32, device=DEVICE)
        y_train = torch.tensor(y_array[train_idx], dtype=torch.float32, device=DEVICE)
        x_val = torch.tensor(x_array[val_idx], dtype=torch.float32, device=DEVICE)
        y_val = torch.tensor(y_array[val_idx], dtype=torch.float32, device=DEVICE)

        model = TabularResNet(x_array.shape[1], hidden_dim=64, dropout=0.30).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss() if task == "binary" else nn.SmoothL1Loss()

        n_train = len(train_idx)
        best_val_loss = float("inf")
        best_val_pred = None

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_train, device=DEVICE)
            batch_losses: list[float] = []
            batch_norms: list[float] = []

            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 4:
                    continue
                optimizer.zero_grad()
                logits = model(x_train[idx])
                loss = loss_fn(logits, y_train[idx])
                loss.backward()

                grad_norm = torch.sqrt(
                    sum(
                        p.grad.detach().pow(2).sum()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                ).item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                batch_losses.append(float(loss.item()))
                batch_norms.append(float(grad_norm))

            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_out = model(x_val)
                val_loss = float(loss_fn(val_out, y_val).item())
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    if task == "binary":
                        best_val_pred = torch.sigmoid(val_out).cpu().numpy()
                    else:
                        best_val_pred = val_out.cpu().numpy()

            epoch_train_losses[ep] += float(np.mean(batch_losses)) / n_folds
            epoch_val_losses[ep] += val_loss / n_folds
            epoch_grad_norms[ep] += float(np.mean(batch_norms)) / n_folds

        oof_preds[val_idx] = best_val_pred

    backprop_history = [
        {
            "epoch": ep + 1,
            "train_loss": round(float(epoch_train_losses[ep]), 5),
            "val_loss": round(float(epoch_val_losses[ep]), 5),
            "grad_l2_norm": round(float(epoch_grad_norms[ep]), 5),
        }
        for ep in range(epochs)
    ]
    return oof_preds, backprop_history


def run_track_1_classifier_hill_climb(treatment_visitors: pd.DataFrame) -> dict[str, Any]:
    """Hill-climb Buy Now prediction from basic baseline to GPU-tuned models & ensemble."""
    print("[Track 1] Starting Buy-Now Classifier Hill-Climb...", flush=True)
    y = treatment_visitors["is_buy_now"].astype(int).to_numpy()
    rich_df = build_rich_features(treatment_visitors)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(rich_df, y))

    ledger: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}

    def record(step_name: str, probs: np.ndarray, notes: str) -> None:
        clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        oof_store[step_name] = clipped
        auc = round(float(roc_auc_score(y, clipped)), 4)
        ll = round(float(log_loss(y, clipped)), 5)
        ledger.append(
            {
                "step": step_name,
                "oof_roc_auc": auc,
                "oof_pr_auc": round(float(average_precision_score(y, clipped)), 4),
                "oof_log_loss": ll,
                "notes": notes,
            }
        )
        print(f"  -> {step_name}: ROC-AUC={auc:.4f}, LogLoss={ll:.5f}", flush=True)

    basic_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    oof_0 = np.zeros(len(y))
    for tr, va in splits:
        x_tr = basic_enc.fit_transform(rich_df.iloc[tr][["device", "browser"]])
        x_va = basic_enc.transform(rich_df.iloc[va][["device", "browser"]])
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(x_tr, y[tr])
        oof_0[va] = clf.predict_proba(x_va)[:, 1]
    record("iter_0_basic_logreg", oof_0, "Baseline: device + browser only")

    def make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
                ("num", StandardScaler(), NUM_COLS),
            ]
        )

    best_lr_auc, best_lr_oof, best_c = -1.0, None, 0.1
    for c_val in [0.05, 0.1, 0.25, 0.5, 1.0]:
        oof = np.zeros(len(y))
        for tr, va in splits:
            prep = make_preprocessor()
            x_tr = prep.fit_transform(rich_df.iloc[tr])
            x_va = prep.transform(rich_df.iloc[va])
            clf = LogisticRegression(C=c_val, max_iter=1000).fit(x_tr, y[tr])
            oof[va] = clf.predict_proba(x_va)[:, 1]
        auc = float(roc_auc_score(y, oof))
        if auc > best_lr_auc:
            best_lr_auc, best_lr_oof, best_c = auc, oof, c_val
    record("iter_1_rich_logreg_tuned", best_lr_oof, f"Engineered pre-click features, best C={best_c}")

    xgb_device = "cuda" if torch.cuda.is_available() else "cpu"
    best_xgb_auc, best_xgb_oof, best_xgb_cfg = -1.0, None, {}
    xgb_grid = [
        {"max_depth": 2, "learning_rate": 0.04, "n_estimators": 100, "reg_lambda": 10.0, "min_child_weight": 10},
        {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 140, "reg_lambda": 12.0, "min_child_weight": 12},
    ]
    for cfg in xgb_grid:
        oof = np.zeros(len(y))
        for tr, va in splits:
            prep = make_preprocessor()
            x_tr = prep.fit_transform(rich_df.iloc[tr])
            x_va = prep.transform(rich_df.iloc[va])
            clf = XGBClassifier(
                **cfg,
                subsample=0.8,
                colsample_bytree=0.7,
                tree_method="hist",
                device=xgb_device,
                eval_metric="logloss",
                random_state=42,
            )
            clf.fit(x_tr, y[tr])
            oof[va] = clf.predict_proba(x_va)[:, 1]
        auc = float(roc_auc_score(y, oof))
        if auc > best_xgb_auc:
            best_xgb_auc, best_xgb_oof, best_xgb_cfg = auc, oof, cfg
    record(
        "iter_2_xgb_cuda_tuned",
        best_xgb_oof,
        f"XGBoost ({xgb_device}) depth={best_xgb_cfg['max_depth']} reg={best_xgb_cfg['reg_lambda']}",
    )

    oof_cb = np.zeros(len(y))
    for tr, va in splits:
        cb = CatBoostClassifier(
            iterations=150,
            depth=4,
            learning_rate=0.04,
            l2_leaf_reg=10.0,
            thread_count=8,
            random_seed=42,
            verbose=0,
        )
        cb.fit(rich_df.iloc[tr], y[tr], cat_features=CAT_COLS)
        oof_cb[va] = cb.predict_proba(rich_df.iloc[va])[:, 1]
    record("iter_3_catboost_native_cat", oof_cb, "CatBoost depth=4 with native OS/device_model categoricals")

    oof_lgb = np.zeros(len(y))
    for tr, va in splits:
        prep = make_preprocessor()
        x_tr = prep.fit_transform(rich_df.iloc[tr])
        x_va = prep.transform(rich_df.iloc[va])
        lgb = LGBMClassifier(
            n_estimators=120,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            min_child_samples=40,
            reg_lambda=10.0,
            subsample=0.8,
            colsample_bytree=0.7,
            random_state=42,
            verbose=-1,
        )
        lgb.fit(x_tr, y[tr])
        oof_lgb[va] = lgb.predict_proba(x_va)[:, 1]
    record("iter_4_lightgbm_regularized", oof_lgb, "LightGBM shallow trees (min_child_samples=40)")

    full_prep = make_preprocessor()
    x_full = full_prep.fit_transform(rich_df)
    oof_nn, backprop_history = train_pytorch_cv(
        x_full, y.astype(np.float32), splits, task="binary", epochs=40, batch_size=256, lr=1e-3
    )
    record("iter_5_pytorch_cuda_resnet", oof_nn, f"PyTorch TabularResNet trained on {DEVICE}")

    blend_keys = [
        "iter_1_rich_logreg_tuned",
        "iter_2_xgb_cuda_tuned",
        "iter_3_catboost_native_cat",
        "iter_4_lightgbm_regularized",
        "iter_5_pytorch_cuda_resnet",
    ]
    mat = np.column_stack([oof_store[k] for k in blend_keys])

    def blend_loss(weights: np.ndarray) -> float:
        w = np.maximum(weights, 0.0)
        w = w / (w.sum() + 1e-12)
        return float(log_loss(y, mat @ w))

    opt = minimize(blend_loss, np.ones(len(blend_keys)) / len(blend_keys), bounds=[(0, 1)] * len(blend_keys))
    best_w = opt.x / opt.x.sum()
    oof_blend = mat @ best_w
    weight_map = {k: round(float(w), 3) for k, w in zip(blend_keys, best_w)}
    record("iter_6_ensemble_blend", oof_blend, f"Weights: {weight_map}")

    return {
        "track": "Track 1 - Buy-Now Classifier Hill-Climb (Strictly Pre-Click)",
        "device_used": str(DEVICE),
        "n_samples": int(len(y)),
        "n_positives": int(y.sum()),
        "hill_climb_ledger": ledger,
        "ensemble_weights": weight_map,
        "pytorch_backprop_history": backprop_history,
    }


def run_track_2_contextual_bandit(treatment_visitors: pd.DataFrame) -> dict[str, Any]:
    """Train Thompson Sampling, LinUCB, and a PyTorch Neural Bandit sequentially on treatment logs."""
    print("[Track 2] Starting Contextual Bandit Online A/B Training...", flush=True)
    tv = treatment_visitors.sort_values("timestamp").reset_index(drop=True)
    rich_df = build_rich_features(tv)

    latency_penalty_weight = 0.65
    excess_latency = np.maximum(0.0, tv["request_time"].to_numpy() - 0.10)
    buy_now_flag = tv["is_buy_now"].astype(float).to_numpy()
    realized_reward_show = buy_now_flag - latency_penalty_weight * excess_latency

    segments = rich_df["os_x_browser"].to_numpy()
    n_steps = len(tv)
    static_treat_cum = np.cumsum(realized_reward_show)

    rng = np.random.default_rng(42)
    ts_stats: dict[str, list[float]] = {}
    ts_rewards = np.zeros(n_steps)
    ts_show_count = 0

    for t in range(n_steps):
        seg = segments[t]
        if seg not in ts_stats:
            ts_stats[seg] = [1.0, 0.0]
        cnt, total_r = ts_stats[seg]
        mean_est = total_r / cnt
        std_est = 0.35 / np.sqrt(cnt)
        sampled_val = rng.normal(mean_est, std_est)
        action = 1 if sampled_val > 0.0 else 0
        if action == 1:
            ts_show_count += 1
            r = realized_reward_show[t]
            ts_rewards[t] = r
            ts_stats[seg][0] += 1.0
            ts_stats[seg][1] += r

    ctx_cols = ["is_mobile_safari", "is_windows_chrome", "is_weekend", "is_late_night", "hour_sin", "hour_cos"]
    x_ctx = np.column_stack([np.ones(n_steps), rich_df[ctx_cols].to_numpy(dtype=np.float64)])
    d = x_ctx.shape[1]
    a_mat = np.eye(d) * 2.0
    b_vec = np.zeros(d)
    alpha_ucb = 0.25
    linucb_rewards = np.zeros(n_steps)
    linucb_show_count = 0

    for t in range(n_steps):
        x_t = x_ctx[t]
        a_inv = np.linalg.inv(a_mat)
        theta = a_inv @ b_vec
        ucb = float(theta @ x_t + alpha_ucb * np.sqrt(x_t @ a_inv @ x_t))
        action = 1 if ucb > 0.0 else 0
        if action == 1:
            linucb_show_count += 1
            r = realized_reward_show[t]
            linucb_rewards[t] = r
            a_mat += np.outer(x_t, x_t)
            b_vec += r * x_t

    torch.manual_seed(42)
    x_tensor = torch.tensor(x_ctx, dtype=torch.float32, device=DEVICE)
    net = nn.Sequential(
        nn.Linear(d, 32),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    ).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    replay_x: list[int] = []
    replay_r: list[float] = []
    neural_rewards = np.zeros(n_steps)
    neural_show_count = 0
    bandit_losses: list[float] = []
    bandit_grad_norms: list[float] = []

    for t in range(n_steps):
        eps = max(0.05, 0.30 * (1.0 - t / n_steps))
        if t < 80 or rng.random() < eps:
            action = int(rng.random() < 0.5)
        else:
            net.eval()
            with torch.no_grad():
                pred = float(net(x_tensor[t : t + 1]).item())
            action = 1 if pred > 0.0 else 0

        if action == 1:
            neural_show_count += 1
            r = float(realized_reward_show[t])
            neural_rewards[t] = r
            replay_x.append(t)
            replay_r.append(r)

        if len(replay_x) >= 32 and t % 40 == 0:
            net.train()
            bx = x_tensor[replay_x]
            by = torch.tensor(replay_r, dtype=torch.float32, device=DEVICE)
            for _ in range(4):
                opt.zero_grad()
                loss = nn.functional.smooth_l1_loss(net(bx).squeeze(-1), by)
                loss.backward()
                gn = torch.sqrt(
                    sum(p.grad.detach().pow(2).sum() for p in net.parameters() if p.grad is not None)
                ).item()
                opt.step()
                bandit_losses.append(float(loss.item()))
                bandit_grad_norms.append(float(gn))

    learned_segments = [
        {
            "segment": seg,
            "shows": int(vals[0] - 1),
            "estimated_net_utility": round(vals[1] / vals[0], 4),
            "decision": "SHOW_BUY_NOW" if (vals[1] / vals[0]) > 0.0 else "HIDE_BUY_NOW",
        }
        for seg, vals in ts_stats.items()
        if vals[0] >= 15
    ]
    learned_segments.sort(key=lambda row: row["estimated_net_utility"], reverse=True)

    checkpoints = list(range(0, n_steps, 100)) + [n_steps - 1]
    ts_cum = np.cumsum(ts_rewards)
    linucb_cum = np.cumsum(linucb_rewards)
    neural_cum = np.cumsum(neural_rewards)

    print(
        f"  -> Bandit Net Utility: Static={static_treat_cum[-1]:.2f}, TS={ts_cum[-1]:.2f}, "
        f"LinUCB={linucb_cum[-1]:.2f}, Neural={neural_cum[-1]:.2f}",
        flush=True,
    )

    return {
        "track": "Track 2 - Contextual Bandit / Online A/B Policy Training",
        "reward_formula": "buy_now_click - 0.65 * max(0, request_time - 0.10s)",
        "bandit_backprop_updates": len(bandit_losses),
        "bandit_initial_loss": round(bandit_losses[0], 5) if bandit_losses else 0.0,
        "bandit_final_loss": round(bandit_losses[-1], 5) if bandit_losses else 0.0,
        "bandit_mean_grad_l2_norm": round(float(np.mean(bandit_grad_norms)), 5) if bandit_grad_norms else 0.0,
        "policy_summary": [
            {"policy": "Static Control (0% Buy Now)", "total_net_utility": 0.0, "show_rate_pct": 0.0},
            {
                "policy": "Static Treatment (100% Buy Now)",
                "total_net_utility": round(float(static_treat_cum[-1]), 2),
                "show_rate_pct": 100.0,
            },
            {
                "policy": "Thompson Sampling (OS x Browser)",
                "total_net_utility": round(float(ts_cum[-1]), 2),
                "show_rate_pct": round(ts_show_count / n_steps * 100.0, 2),
            },
            {
                "policy": "LinUCB (Contextual Linear)",
                "total_net_utility": round(float(linucb_cum[-1]), 2),
                "show_rate_pct": round(linucb_show_count / n_steps * 100.0, 2),
            },
            {
                "policy": f"PyTorch Neural Bandit ({DEVICE})",
                "total_net_utility": round(float(neural_cum[-1]), 2),
                "show_rate_pct": round(neural_show_count / n_steps * 100.0, 2),
            },
        ],
        "learned_segment_decisions": learned_segments,
        "cumulative_curves": {
            "steps": checkpoints,
            "static_treatment": [round(float(static_treat_cum[i]), 2) for i in checkpoints],
            "thompson_sampling": [round(float(ts_cum[i]), 2) for i in checkpoints],
            "linucb": [round(float(linucb_cum[i]), 2) for i in checkpoints],
            "neural_bandit": [round(float(neural_cum[i]), 2) for i in checkpoints],
        },
    }


def run_track_3_latency_predictor(combined_clicks: pd.DataFrame) -> dict[str, Any]:
    """Predict server response time (ms) and >500ms spike risk across all 10,000 requests."""
    print("[Track 3] Starting Server Latency & Slow-Spike Predictor...", flush=True)
    feat = build_rich_features(combined_clicks)
    feat["variant"] = combined_clicks["variant"].astype(str)
    feat["cta"] = combined_clicks["cta"].astype(str)
    feat["status_code"] = combined_clicks["status"].astype(str)

    cat_lat = CAT_COLS + ["variant", "cta", "status_code"]
    y_log_rt = np.log1p(combined_clicks["request_time"].to_numpy(dtype=np.float64))
    y_rt_ms = combined_clicks["request_time"].to_numpy(dtype=np.float64) * 1000.0
    y_slow = (combined_clicks["request_time"] > 0.5).astype(int).to_numpy()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_splits = list(kf.split(feat))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cls_splits = list(skf.split(feat, y_slow))

    def make_lat_prep() -> ColumnTransformer:
        return ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_lat),
                ("num", StandardScaler(), NUM_COLS),
            ]
        )

    xgb_device = "cuda" if torch.cuda.is_available() else "cpu"
    reg_results = []

    def eval_reg(name: str, pred_log: np.ndarray) -> None:
        pred_ms = np.expm1(np.clip(pred_log, 0.0, 3.0)) * 1000.0
        mae = round(float(mean_absolute_error(y_rt_ms, pred_ms)), 2)
        rmse = round(float(root_mean_squared_error(y_rt_ms, pred_ms)), 2)
        r2 = round(float(r2_score(y_log_rt, pred_log)), 4)
        reg_results.append({"model": name, "oof_mae_ms": mae, "oof_rmse_ms": rmse, "oof_r2_log": r2})
        print(f"  -> {name}: MAE={mae}ms, R2(log)={r2}", flush=True)

    oof_ridge = np.zeros(len(feat))
    for tr, va in reg_splits:
        prep = make_lat_prep()
        x_tr = prep.fit_transform(feat.iloc[tr])
        x_va = prep.transform(feat.iloc[va])
        oof_ridge[va] = Ridge(alpha=10.0).fit(x_tr, y_log_rt[tr]).predict(x_va)
    eval_reg("Ridge Regression", oof_ridge)

    oof_xgb_r = np.zeros(len(feat))
    for tr, va in reg_splits:
        prep = make_lat_prep()
        x_tr = prep.fit_transform(feat.iloc[tr])
        x_va = prep.transform(feat.iloc[va])
        reg = XGBRegressor(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            reg_lambda=5.0,
            tree_method="hist",
            device=xgb_device,
            random_state=42,
        )
        reg.fit(x_tr, y_log_rt[tr])
        oof_xgb_r[va] = reg.predict(x_va)
    eval_reg(f"XGBoost Regressor ({xgb_device})", oof_xgb_r)

    oof_cb_r = np.zeros(len(feat))
    for tr, va in reg_splits:
        cb = CatBoostRegressor(
            iterations=150, depth=5, learning_rate=0.06, thread_count=8, random_seed=42, verbose=0
        )
        cb.fit(feat.iloc[tr], y_log_rt[tr], cat_features=cat_lat)
        oof_cb_r[va] = cb.predict(feat.iloc[va])
    eval_reg("CatBoost Regressor", oof_cb_r)

    x_full_lat = make_lat_prep().fit_transform(feat)
    oof_nn_r, reg_backprop_history = train_pytorch_cv(
        x_full_lat, y_log_rt.astype(np.float32), reg_splits, task="regression", epochs=35, batch_size=512, lr=2e-3
    )
    eval_reg(f"PyTorch TabularResNet ({DEVICE})", oof_nn_r)

    cls_results = []
    for name, builder in [
        ("Logistic Regression", lambda: LogisticRegression(C=0.5, max_iter=1000)),
        (
            f"XGBoost Classifier ({xgb_device})",
            lambda: XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.04,
                reg_lambda=8.0,
                tree_method="hist",
                device=xgb_device,
                eval_metric="logloss",
                random_state=42,
            ),
        ),
    ]:
        oof_p = np.zeros(len(feat))
        for tr, va in cls_splits:
            prep = make_lat_prep()
            x_tr = prep.fit_transform(feat.iloc[tr])
            x_va = prep.transform(feat.iloc[va])
            clf = builder().fit(x_tr, y_slow[tr])
            oof_p[va] = clf.predict_proba(x_va)[:, 1]
        cls_results.append(
            {
                "model": name,
                "oof_roc_auc": round(float(roc_auc_score(y_slow, oof_p)), 4),
                "oof_pr_auc": round(float(average_precision_score(y_slow, oof_p)), 4),
            }
        )

    return {
        "track": "Track 3 - Server Latency & Slow-Spike (>500ms) Predictor",
        "n_requests": int(len(feat)),
        "n_slow_gt_500ms": int(y_slow.sum()),
        "latency_regression_benchmark": reg_results,
        "slow_spike_classification_benchmark": cls_results,
        "pytorch_backprop_history": reg_backprop_history,
    }


def main() -> dict[str, Any]:
    start_time = time.time()
    datasets = load_experiment_datasets()

    track_1 = run_track_1_classifier_hill_climb(datasets.treatment_visitors)
    track_2 = run_track_2_contextual_bandit(datasets.treatment_visitors)
    track_3 = run_track_3_latency_predictor(datasets.combined_clicks)

    elapsed = round(time.time() - start_time, 2)
    payload = {
        "hardware": {
            "device": str(DEVICE),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_seconds": elapsed,
        },
        "track_1_classifier_hill_climb": track_1,
        "track_2_contextual_bandit": track_2,
        "track_3_latency_predictor": track_3,
    }

    out_path = PROJECT_ROOT / "outputs" / "gpu_training_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"GPU Training Suite finished in {elapsed}s on {payload['hardware']['gpu_name']}", flush=True)
    return payload


if __name__ == "__main__":
    main()
