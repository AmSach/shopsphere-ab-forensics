"""Build a clean, simple, 6-cell Colab submission notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "shopsphere_simple_submission.ipynb"


def build_simple_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    # Cell 1: Load & Parse Logs
    cells.append(
        nbf.v4.new_markdown_cell(
            "# ShopSphere A/B Test: Clean Submission Notebook\n\n"
            "## 1. Load and Parse Both Nginx Logs\n"
            "Reads `control_add_to_cart_access.log` and `treatment_add_to_cart_buy_now_access.log`, "
            "extracts the OS from `user_agent`, and keeps each visitor's first click."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "import re\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from scipy.stats import fisher_exact\n\n"
            "PATTERN = re.compile(\n"
            "    r'^(?P<ip>\\S+) - - \\[(?P<time>[^\\]]+)\\] \"(?P<method>\\S+) (?P<path>\\S+) (?P<protocol>[^\"]+)\" '\n"
            "    r'(?P<status>\\d+) (?P<bytes>\\d+) \"(?P<referrer>[^\"]*)\" \"(?P<user_agent>[^\"]*)\" '\n"
            "    r'rt=(?P<request_time>\\S+) request_id=(?P<request_id>\\S+) visitor_id=(?P<visitor_id>\\S+) '\n"
            "    r'experiment=(?P<experiment>\\S+) variant=(?P<variant>\\S+) device=(?P<device>\\S+) '\n"
            "    r'browser=(?P<browser>[a-z_]+)(?: cta=(?P<cta>[a-z_]+))?$'\n"
            ")\n\n"
            "def parse_os(ua):\n"
            "    for key, name in [('iPhone', 'iOS'), ('Android', 'Android'), ('Windows', 'Windows'), ('Macintosh', 'macOS'), ('Linux', 'Linux')]:\n"
            "        if key in ua: return name\n"
            "    return 'Other'\n\n"
            "def load_log(path):\n"
            "    rows = [PATTERN.match(line.strip()).groupdict() for line in Path(path).open(encoding='utf-8') if PATTERN.match(line.strip())]\n"
            "    df = pd.DataFrame(rows)\n"
            "    df['status'] = df['status'].astype(int)\n"
            "    df['request_time'] = df['request_time'].astype(float)\n"
            "    df['timestamp'] = pd.to_datetime(df['time'], format='%d/%b/%Y:%H:%M:%S %z', utc=True)\n"
            "    df['cta'] = df['cta'].fillna('add_to_cart')\n"
            "    df['os'] = df['user_agent'].map(parse_os)\n"
            "    df['hour'] = df['timestamp'].dt.tz_convert('Asia/Kolkata').dt.hour\n"
            "    return df\n\n"
            "ctrl_path = Path('../data/control_add_to_cart_access.log')\n"
            "treat_path = Path('../data/treatment_add_to_cart_buy_now_access.log')\n"
            "if not ctrl_path.exists():\n"
            "    from google.colab import files\n"
            "    up = files.upload()\n"
            "    ctrl_path = Path([k for k in up if 'control' in k.lower()][0])\n"
            "    treat_path = Path([k for k in up if 'treatment' in k.lower()][0])\n\n"
            "control, treatment = load_log(ctrl_path), load_log(treat_path)\n"
            "clicks = pd.concat([control, treatment], ignore_index=True)\n"
            "visitors = clicks.sort_values('timestamp').drop_duplicates(['variant', 'visitor_id'], keep='first')\n"
            "tv = visitors[visitors['variant'] == 'treatment'].copy()\n"
            "tv['buy_now'] = (tv['cta'] == 'buy_now').astype(int)\n"
            "tv['group'] = np.where((tv['device'] == 'mobile') & (tv['browser'] == 'safari'), 'Mobile Safari', 'Other visitors')\n"
            "print(f'Clicks: {len(control)} ctrl, {len(treatment)} treat | Crossover: {len(set(control.visitor_id) & set(treatment.visitor_id))}')\n"
            "print('Device balance:'); print(pd.crosstab(clicks['variant'], clicks['device']))\n"
            "print('Browser mix (%):'); print((pd.crosstab([clicks['variant'], clicks['device']], clicks['browser'], normalize='index') * 100).round(1))"
        )
    )

    # Cell 2: Assignment Baseline & Zero-Based Bar Chart
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Assignment Baseline & Bar Chart\n"
            "Compare Mobile Safari against all other treatment visitors and run Fisher's exact test."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "summary = tv.groupby('group')['buy_now'].agg(visitors='count', buy_now='sum', rate='mean')\n"
            "summary['pct'] = (summary['rate'] * 100).round(2)\n"
            "print(summary)\n\n"
            "s_rate, o_rate = summary.loc['Mobile Safari', 'rate'], summary.loc['Other visitors', 'rate']\n"
            "print(f'Overall Buy Now: {tv.buy_now.mean()*100:.2f}% | Diff: {(s_rate-o_rate)*100:.2f} pp | Relative: {s_rate/o_rate:.2f}x')\n\n"
            "ct = pd.crosstab(tv['group'], tv['cta']).loc[['Mobile Safari', 'Other visitors'], ['buy_now', 'add_to_cart']]\n"
            "odds_ratio, p_val = fisher_exact(ct.to_numpy())\n"
            "print(f'Fisher OR = {odds_ratio:.3f}, p-value = {p_val:.2e}')\n\n"
            "ax = summary.loc[['Other visitors', 'Mobile Safari'], 'pct'].plot(kind='bar', color=['#7f8c8d', '#2e86c1'], figsize=(6.5, 3.8))\n"
            "ax.set_title('Buy Now uptake among treatment visitors')\n"
            "ax.set_ylabel('Visitors choosing Buy Now (%)')\n"
            "ax.set_ylim(0, 18)\n"
            "ax.bar_label(ax.containers[0], fmt='%.1f%%')\n"
            "plt.xticks(rotation=0); plt.tight_layout(); plt.show()"
        )
    )

    # Cell 3: Two Extra Checks Hidden in the Logs
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Two Extra Checks Hidden in the Logs\n"
            "1. **Same-phone iPhone check:** Compare Safari vs Chrome on iOS phones only.\n"
            "2. **Server speed by button:** Check whether `/api/v1/checkout/buy-now` is slower than Add to Cart."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "ios = tv[(tv['os'] == 'iOS') & (tv['device'] == 'mobile')]\n"
            "print('iPhone-only Buy Now rates:')\n"
            "print(ios.groupby('browser')['buy_now'].agg(['count', 'sum', lambda s: round(s.mean()*100, 2)]))\n"
            "_, ios_p = fisher_exact(pd.crosstab(ios['browser'], ios['cta']).loc[['safari', 'chrome'], ['buy_now', 'add_to_cart']].to_numpy())\n"
            "print(f'iPhone-only Fisher p-value: {ios_p:.4f}\\n')\n\n"
            "print('Overall variant guardrails (Step 20):')\n"
            "print(clicks.assign(ok=clicks['status'].between(200, 299)).groupby('variant').agg(requests=('request_id','count'), success_pct=('ok', lambda s: round(s.mean()*100, 2)), median_s=('request_time','median'), p95_s=('request_time', lambda s: s.quantile(0.95))).round(3))\n\n"
            "print('Server latency by button:')\n"
            "print(clicks.groupby(['variant', 'cta'])['request_time'].agg(requests='count', median_s='median', p95_s=lambda s: s.quantile(0.95), slow_gt_500ms=lambda s: int((s > 0.5).sum())).round(3))"
        )
    )

    # Cell 4: Simple ML Check (Logistic Regression vs XGBoost + Leakage Trap)
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Simple ML Check: Logistic Regression vs XGBoost (+ Leakage Trap)\n"
            "Predict `buy_now` using only pre-click fields (`device`, `browser`, `os`, `protocol`, `hour`). "
            "Then show how adding `request_time` cheats."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import roc_auc_score\n"
            "from sklearn.model_selection import StratifiedKFold, cross_val_predict\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
            "from xgboost import XGBClassifier\n\n"
            "pre_cols = ['device', 'browser', 'os', 'protocol', 'hour']\n"
            "prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), pre_cols[:4]), ('num', StandardScaler(), ['hour'])])\n"
            "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "y = tv['buy_now'].to_numpy()\n\n"
            "for name, clf in [('Logistic Regression', LogisticRegression(C=0.5, max_iter=1000)), ('XGBoost (depth=3)', XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42))]:\n"
            "    probs = cross_val_predict(Pipeline([('p', prep), ('c', clf)]), tv[pre_cols], y, cv=cv, method='predict_proba')[:, 1]\n"
            "    print(f'{name:22s} | 5-Fold ROC-AUC = {roc_auc_score(y, probs):.4f}')\n\n"
            "prep_leak = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), pre_cols[:4]), ('num', StandardScaler(), ['hour', 'request_time'])])\n"
            "leak_probs = cross_val_predict(Pipeline([('p', prep_leak), ('c', XGBClassifier(n_estimators=100, max_depth=3, eval_metric='logloss', random_state=42))]), tv[pre_cols + ['request_time']], y, cv=cv, method='predict_proba')[:, 1]\n"
            "print(f'XGBoost + request_time | 5-Fold ROC-AUC = {roc_auc_score(y, leak_probs):.4f} (target leakage!)')"
        )
    )

    # Cell 5: Simple Live Routing (15-Line Thompson Sampling)
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Simple Live Routing: 15-Line Thompson Sampling\n"
            "When slow checkouts cost `1.0` per second over `100ms`, hiding Buy Now on low-uptake groups beats showing it to everyone."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "tv_sorted = tv.sort_values('timestamp').reset_index(drop=True)\n"
            "reward_show = tv_sorted['buy_now'].to_numpy() - 1.0 * np.maximum(0.0, tv_sorted['request_time'].to_numpy() - 0.10)\n"
            "segs = (tv_sorted['os'] + '|' + tv_sorted['browser']).to_numpy()\n\n"
            "rng, stats, ts_total = np.random.default_rng(42), {}, 0.0\n"
            "for seg, r in zip(segs, reward_show):\n"
            "    cnt, tot = stats.get(seg, (1.0, 0.0))\n"
            "    if rng.normal(tot / cnt, 0.35 / np.sqrt(cnt)) > 0:\n"
            "        ts_total += r\n"
            "        stats[seg] = (cnt + 1.0, tot + r)\n\n"
            "print(f'Static 100% Buy Now net utility: {reward_show.sum():.2f}')\n"
            "print(f'Thompson Sampling net utility:   {ts_total:.2f}')"
        )
    )

    # Cell 6: All 8 Assignment Questions Answered
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Answers to All 8 Assignment Questions\n"
            "1. **What does one row represent?** One HTTP POST click request to Add to Cart or Buy Now, not a unique person or page view.\n"
            "2. **Why 5,000 clicks but 4,200 visitors?** 736 visitors clicked 2 to 4 times, adding 800 repeat clicks.\n"
            "3. **Why keep only the first click?** One row per visitor matches how visitors were split and avoids double-counting repeat clickers.\n"
            "4. **Overall Buy Now share in treatment:** `210 / 4,200` = **5.00%**.\n"
            "5. **Mobile Safari vs other visitors:** **14.93%** (`20/134`) vs **4.67%** (`190/4,066`), `+10.26 pp` and `3.19x`. Even on iPhones alone, Safari (`14.93%`) beats Chrome (`4.29%`) by `3.48x`.\n"
            "6. **What p < 0.05 suggests:** Fisher `p = 7.9e-6` means random sampling luck is an unlikely explanation; it does not prove causation or profit.\n"
            "7. **Why this does not prove Safari caused it:** Visitors were not randomly assigned to browsers.\n"
            "8. **Extra data needed for product-page conversion:** Page-view exposure logs for all visitors (including non-clickers) plus completed purchase records."
        )
    )

    nb["cells"] = cells
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    out = build_simple_notebook()
    print("Built simple notebook:", out)
