"""Build a clean, plain-English Google Colab notebook for all 10 passes."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "shopsphere_10_pass_master_analysis.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# ShopSphere A/B Test: 10-Pass Python Analysis\n\n"
            "This notebook analyzes `control_add_to_cart_access.log` and `treatment_add_to_cart_buy_now_access.log` "
            "in **10 passes**, starting with the exact assignment steps and then checking deeper questions "
            "hidden in the raw Nginx logs (same-phone iOS comparison, Buy Now server speed, small-group noise, "
            "model comparison with Logistic Regression / XGBoost / Neural Net, bootstrap intervals, and why "
            "missing page-view counts stop us from claiming conversion lift).\n\n"
            "Run Cell 1 to load the two logs automatically (from `../data/` locally, or via file upload in Google Colab)."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import re\n"
            "import warnings\n"
            "from pathlib import Path\n\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from scipy.stats import beta as beta_dist, chi2_contingency, fisher_exact, mannwhitneyu, norm\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.exceptions import ConvergenceWarning\n"
            "from sklearn.linear_model import LinearRegression, LogisticRegression\n"
            "from sklearn.metrics import brier_score_loss, roc_auc_score\n"
            "from sklearn.model_selection import StratifiedKFold, cross_val_predict\n"
            "from sklearn.neural_network import MLPClassifier\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
            "from xgboost import XGBClassifier\n\n"
            "def resolve_log_paths():\n"
            "    candidates = [\n"
            "        (Path('../data/control_add_to_cart_access.log'), Path('../data/treatment_add_to_cart_buy_now_access.log')),\n"
            "        (Path('control_add_to_cart_access.log'), Path('treatment_add_to_cart_buy_now_access.log')),\n"
            "        (Path('control_add_to_cart_access.log.txt'), Path('treatment_add_to_cart_buy_now_access.log.txt')),\n"
            "    ]\n"
            "    for ctrl, treat in candidates:\n"
            "        if ctrl.exists() and treat.exists():\n"
            "            return ctrl, treat\n"
            "    from google.colab import files\n"
            "    uploaded = files.upload()\n"
            "    ctrl_name = [k for k in uploaded if 'control' in k.lower()][0]\n"
            "    treat_name = [k for k in uploaded if 'treatment' in k.lower()][0]\n"
            "    return Path(ctrl_name), Path(treat_name)\n\n"
            "CONTROL_LOG, TREATMENT_LOG = resolve_log_paths()\n"
            "print('Using logs:', CONTROL_LOG, TREATMENT_LOG)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 1: Assignment Baseline (Steps 1-22)\n"
            "Parse both logs, check row counts and visitor overlap, keep each visitor's first click, "
            "compare Mobile Safari against everyone else, and run Fisher's exact test."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "NGINX_PATTERN = re.compile(\n"
            "    r'^(?P<ip>\\S+) - - \\[(?P<time>[^\\]]+)\\] '\n"
            "    r'\"(?P<method>\\S+) (?P<path>\\S+) (?P<protocol>[^\"]+)\" '\n"
            "    r'(?P<status>\\d+) (?P<bytes>\\d+) '\n"
            "    r'\"(?P<referrer>[^\"]*)\" \"(?P<user_agent>[^\"]*)\" '\n"
            "    r'rt=(?P<request_time>\\S+) request_id=(?P<request_id>\\S+) '\n"
            "    r'visitor_id=(?P<visitor_id>\\S+) experiment=(?P<experiment>\\S+) '\n"
            "    r'variant=(?P<variant>\\S+) device=(?P<device>\\S+) '\n"
            "    r'browser=(?P<browser>[a-z_]+)(?: cta=(?P<cta>[a-z_]+))?$'\n"
            ")\n\n"
            "def extract_os(ua: str) -> str:\n"
            "    for token, label in [('iPhone', 'iOS'), ('Android', 'Android'), ('Windows', 'Windows'), ('Macintosh', 'macOS'), ('Linux', 'Linux')]:\n"
            "        if token in ua:\n"
            "            return label\n"
            "    return 'Other'\n\n"
            "def read_nginx_log(path: Path) -> pd.DataFrame:\n"
            "    rows, unparsed = [], 0\n"
            "    with path.open(encoding='utf-8') as fh:\n"
            "        for line in fh:\n"
            "            m = NGINX_PATTERN.match(line.strip())\n"
            "            if m: rows.append(m.groupdict())\n"
            "            else: unparsed += 1\n"
            "    df = pd.DataFrame(rows)\n"
            "    df['status'] = df['status'].astype(int)\n"
            "    df['bytes'] = df['bytes'].astype(int)\n"
            "    df['request_time'] = df['request_time'].astype(float)\n"
            "    df['timestamp'] = pd.to_datetime(df['time'], format='%d/%b/%Y:%H:%M:%S %z', utc=True)\n"
            "    df['cta'] = df['cta'].fillna('add_to_cart')\n"
            "    ist = df['timestamp'].dt.tz_convert('Asia/Kolkata')\n"
            "    df['ist_date'] = ist.dt.date\n"
            "    df['ist_hour'] = ist.dt.hour\n"
            "    df['ist_dayofweek'] = ist.dt.dayofweek\n"
            "    df['operating_system'] = df['user_agent'].map(extract_os)\n"
            "    df['is_ipv6'] = df['ip'].str.contains(':', regex=False)\n"
            "    df['is_http_success'] = df['status'].between(200, 299)\n"
            "    df['is_buy_now'] = df['cta'] == 'buy_now'\n"
            "    df['is_mobile_safari'] = (df['device'] == 'mobile') & (df['browser'] == 'safari')\n"
            "    print(f'{path.name}: {len(df)} rows, {unparsed} unparsed')\n"
            "    return df\n\n"
            "control_clicks = read_nginx_log(CONTROL_LOG)\n"
            "treatment_clicks = read_nginx_log(TREATMENT_LOG)\n"
            "combined_clicks = pd.concat([control_clicks, treatment_clicks], ignore_index=True)\n\n"
            "crossover = len(set(control_clicks['visitor_id']) & set(treatment_clicks['visitor_id']))\n"
            "visitor_first_clicks = combined_clicks.sort_values('timestamp').drop_duplicates(['variant', 'visitor_id'], keep='first')\n"
            "treatment_visitors = visitor_first_clicks[visitor_first_clicks['variant'] == 'treatment'].copy()\n"
            "treatment_visitors['visitor_group'] = np.where(treatment_visitors['is_mobile_safari'], 'Mobile Safari', 'Other visitors')\n\n"
            "summary = treatment_visitors.groupby('visitor_group').agg(\n"
            "    visitors=('visitor_id', 'count'),\n"
            "    buy_now_visitors=('is_buy_now', 'sum'),\n"
            "    buy_now_pct=('is_buy_now', lambda s: round(s.mean() * 100, 2)),\n"
            ")\n"
            "ct = pd.crosstab(treatment_visitors['visitor_group'], treatment_visitors['cta']).loc[['Mobile Safari', 'Other visitors'], ['buy_now', 'add_to_cart']]\n"
            "odds_ratio, p_val = fisher_exact(ct.to_numpy())\n"
            "print(f'Visitors in both groups: {crossover}')\n"
            "print(summary)\n"
            "print(f'Fisher OR = {odds_ratio:.3f}, p-value = {p_val:.2e}')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 2: Repeat-Click Check\n"
            "736 treatment visitors clicked more than once. Did any of them switch between Add to Cart and Buy Now?"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "vc = treatment_clicks['visitor_id'].value_counts()\n"
            "repeat_df = treatment_clicks[treatment_clicks['visitor_id'].isin(vc[vc > 1].index)].sort_values(['visitor_id', 'timestamp'])\n"
            "rep_stats = repeat_df.groupby('visitor_id').agg(\n"
            "    clicks=('cta', 'count'),\n"
            "    unique_ctas=('cta', 'nunique'),\n"
            "    gap_days=('timestamp', lambda s: (s.max() - s.min()).total_seconds() / 86400.0),\n"
            ")\n"
            "print('Repeat treatment visitors:', len(rep_stats))\n"
            "print('Visitors who switched buttons:', int((rep_stats['unique_ctas'] > 1).sum()))\n"
            "print('Median days between first and last click:', round(rep_stats['gap_days'].median(), 2))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 3: Same-Phone Check (iPhone Safari vs iPhone Chrome)\n"
            "A common objection is that Safari users are just iPhone owners with higher spending power. "
            "Because the logs include both Safari and Chrome on iOS, we can compare them on the same phones."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "ios_mobile = treatment_visitors[(treatment_visitors['operating_system'] == 'iOS') & (treatment_visitors['device'] == 'mobile')]\n"
            "ios_ct = pd.crosstab(ios_mobile['browser'], ios_mobile['cta']).loc[['safari', 'chrome'], ['buy_now', 'add_to_cart']]\n"
            "ios_or, ios_p = fisher_exact(ios_ct.to_numpy())\n"
            "ios_rates = ios_mobile.groupby('browser')['is_buy_now'].agg(['count', 'sum', lambda s: round(s.mean()*100, 2)])\n"
            "ios_rates.columns = ['visitors', 'buy_now', 'rate_pct']\n"
            "print('iPhone only (Safari vs Chrome):')\n"
            "print(ios_rates)\n"
            "print(f'iPhone-only Fisher OR = {ios_or:.3f}, p = {ios_p:.4f}')\n\n"
            "print('\\nDesktop Chrome by OS (notice Windows is much lower):')\n"
            "dc = treatment_visitors[(treatment_visitors['device'] == 'desktop') & (treatment_visitors['browser'] == 'chrome')]\n"
            "print(dc.groupby('operating_system')['is_buy_now'].agg(['count', 'sum', lambda s: round(s.mean()*100, 2)]))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 4: Server Speed by Button\n"
            "Checking speed only by control vs treatment hides a big gap: the Buy Now endpoint is nearly 2x slower "
            "at the median (149ms vs 77ms), and slow requests over 500ms doubled in treatment (106 vs 53)."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "lat_table = combined_clicks.groupby(['variant', 'cta'])['request_time'].agg(\n"
            "    requests='count', mean_s='mean', median_s='median',\n"
            "    p95_s=lambda s: s.quantile(0.95), max_s='max',\n"
            "    slow_gt_500ms=lambda s: int((s > 0.5).sum()),\n"
            ").round(4)\n"
            "print(lat_table)\n"
            "u_stat, mwu_p = mannwhitneyu(\n"
            "    treatment_clicks.loc[treatment_clicks['cta'] == 'buy_now', 'request_time'],\n"
            "    treatment_clicks.loc[treatment_clicks['cta'] == 'add_to_cart', 'request_time'],\n"
            ")\n"
            "print(f'Buy Now vs Add-to-Cart speed Mann-Whitney p = {mwu_p:.2e}')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 5: Bayesian Estimate & Adjusting Tiny Browser Groups\n"
            "Compute the direct probability that Mobile Safari's true rate is higher than other visitors, "
            "and pull tiny browser groups (like 5 desktop Safari users) back toward the 5% average instead of calling them 0%."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "rng = np.random.default_rng(42)\n"
            "s_k, s_n = int(treatment_visitors.loc[treatment_visitors['is_mobile_safari'], 'is_buy_now'].sum()), int(treatment_visitors['is_mobile_safari'].sum())\n"
            "o_k, o_n = int(treatment_visitors.loc[~treatment_visitors['is_mobile_safari'], 'is_buy_now'].sum()), int((~treatment_visitors['is_mobile_safari']).sum())\n"
            "s_draws = rng.beta(1 + s_k, 1 + s_n - s_k, 100_000)\n"
            "o_draws = rng.beta(1 + o_k, 1 + o_n - o_k, 100_000)\n"
            "diff_pp = (s_draws - o_draws) * 100.0\n"
            "print(f'P(Safari > Other) = {np.mean(s_draws > o_draws)*100:.3f}%')\n"
            "print(f'95% range for difference: [{np.quantile(diff_pp, 0.025):.2f}, {np.quantile(diff_pp, 0.975):.2f}] percentage points')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 6: Model Comparison (Logistic Regression vs XGBoost vs Neural Net vs OLS)\n"
            "Test whether a fancier model actually helps predict Buy Now from pre-click fields "
            "(device, browser, OS, protocol, hour, day, IPv6). Then show why adding `request_time` cheats: "
            "server response time happens *after* the click, so XGBoost jumps to a fake 0.86 AUC."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "y = treatment_visitors['is_buy_now'].astype(int).to_numpy()\n"
            "cat_cols = ['device', 'browser', 'operating_system', 'protocol']\n"
            "num_cols = ['ist_hour', 'ist_dayofweek', 'is_ipv6']\n"
            "X_pre = treatment_visitors[cat_cols + num_cols].copy()\n"
            "X_pre['is_ipv6'] = X_pre['is_ipv6'].astype(int)\n\n"
            "prep = ColumnTransformer([\n"
            "    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),\n"
            "    ('num', StandardScaler(), num_cols),\n"
            "])\n"
            "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "models = {\n"
            "    'Logistic Regression (pre-click)': Pipeline([('p', prep), ('c', LogisticRegression(C=0.5, max_iter=1000))]),\n"
            "    'XGBoost (pre-click)': Pipeline([('p', prep), ('c', XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42))]),\n"
            "    'MLP Neural Net (pre-click)': Pipeline([('p', prep), ('c', MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.1, max_iter=400, early_stopping=True, random_state=42))]),\n"
            "}\n"
            "for name, est in models.items():\n"
            "    with warnings.catch_warnings():\n"
            "        warnings.simplefilter('ignore', ConvergenceWarning)\n"
            "        probs = cross_val_predict(est, X_pre, y, cv=cv, method='predict_proba')[:, 1]\n"
            "    print(f'{name:32s} | ROC-AUC = {roc_auc_score(y, probs):.4f} | Brier = {brier_score_loss(y, probs):.5f}')\n\n"
            "ols_preds = cross_val_predict(Pipeline([('p', prep), ('r', LinearRegression())]), X_pre, y, cv=cv)\n"
            "print(f'OLS Linear Regression            | Negative predictions (<0): {int((ols_preds < 0).sum())} (invalid probabilities)')\n\n"
            "X_leak = X_pre.copy()\n"
            "X_leak['request_time'] = treatment_visitors['request_time'].to_numpy()\n"
            "prep_leak = ColumnTransformer([\n"
            "    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),\n"
            "    ('num', StandardScaler(), num_cols + ['request_time']),\n"
            "])\n"
            "leak_probs = cross_val_predict(Pipeline([('p', prep_leak), ('c', XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42))]), X_leak, y, cv=cv, method='predict_proba')[:, 1]\n"
            "print(f'XGBoost (LEAKED request_time)    | ROC-AUC = {roc_auc_score(y, leak_probs):.4f} (cheating via post-click speed)')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 7 & Pass 8: Bootstrap Range & Missing Page Views\n"
            "Check the lift range using 10,000 bootstrap resamples, then show why 4,200 clicking visitors in both "
            "groups tells us nothing about conversion rate until we know how many people viewed each page."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "b_s = rng.binomial(s_n, s_k / s_n, 10_000) / s_n\n"
            "b_o = rng.binomial(o_n, o_k / o_n, 10_000) / o_n\n"
            "b_diff = (b_s - b_o) * 100.0\n"
            "print(f'Bootstrap 95% CI: [{np.quantile(b_diff, 0.025):.2f}, {np.quantile(b_diff, 0.975):.2f}] pp')\n\n"
            "views = [25_000, 40_000, 50_000, 60_000, 80_000]\n"
            "mat = pd.DataFrame(\n"
            "    [[round((4200 / tv - 4200 / cv_) * 100, 2) for tv in views] for cv_ in views],\n"
            "    index=[f'Ctrl {v//1000}k views' for v in views],\n"
            "    columns=[f'Treat {v//1000}k views' for v in views],\n"
            ")\n"
            "print('\\nTrue Click-Rate Difference (pp) across unknown page-view counts:')\n"
            "print(mat)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Pass 9 & Pass 10: Recommendation & Answers to All 8 Questions\n\n"
            "### Recommendation\n"
            "Do **not** roll out Buy Now to everyone yet. First fix the Buy Now endpoint speed (currently 149ms vs 77ms "
            "median, with 2x as many slow requests over 500ms) and log every product-page view. Then run a proper "
            "exposure-tracked A/B test so we can measure real conversion and completed orders.\n\n"
            "### Answers to the 8 Assignment Questions\n"
            "1. **What does one row represent?** One HTTP POST request when a visitor clicks Add to Cart or Buy Now (not a unique person and not a page view).\n"
            "2. **Why 5,000 clicks but 4,200 visitors?** 736 visitors clicked between 2 and 4 times, adding 800 repeat clicks.\n"
            "3. **Why keep only the first click?** One row per visitor matches how users were split into control vs treatment and avoids double-counting repeat clickers.\n"
            "4. **Overall Buy Now share in treatment:** `210 / 4,200` = **5.00%**.\n"
            "5. **Mobile Safari vs other visitors:** **14.93%** (`20/134`) vs **4.67%** (`190/4,066`) — `+10.26` percentage points higher and `3.19x` the rate. Even on iPhones alone, Safari (`14.93%`) beats iPhone Chrome (`4.29%`) by `3.48x`.\n"
            "6. **What p < 0.05 suggests:** Fisher `p = 7.9e-6` means random sampling luck is a very weak explanation for a gap this size. It does not prove causation or profit.\n"
            "7. **Why this does not prove Safari caused it:** Users were not randomly assigned to browsers. Even on iPhones, Safari users may have Apple Pay or saved cards set up differently than Chrome users.\n"
            "8. **Extra data needed for product-page conversion:** A log of every visitor who viewed the control or treatment page (including people who never clicked), plus completed purchase records linked by `visitor_id`."
        )
    )

    nb["cells"] = cells
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    out = build_notebook()
    print("Built plain-English notebook:", out)
