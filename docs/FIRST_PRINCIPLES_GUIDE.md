# ShopSphere A/B Test: Complete Hand-Holding Engineering Handbook

Live Dashboard: **https://shopsphereforensics.vercel.app**

This single document explains **everything** in `shopsphere-ab-forensics` from zero. Nothing is left out or assumed. Even if you have never written Python, machine learning, statistics, or JavaScript before, you can read this top to bottom, understand every file and line, run the demo live in front of your professor, answer every follow-up question, and edit or add features yourself.

---

## Table of Contents

1. [Purpose of the Research, What We Found, How This Helps, and Raw Log Dictionary](#1-purpose-of-the-research-what-we-found-how-this-helps-and-raw-log-dictionary)
2. [The 7 First-Principles Ideas Behind Every Check](#2-the-7-first-principles-ideas-behind-every-check)
3. [Python, Pandas, Regex, ML, and JavaScript Cheat Sheet (From Zero)](#3-python-pandas-regex-ml-and-javascript-cheat-sheet-from-zero)
4. [Simplified Project Map: Folders, Layers, and the 4 Data Tables](#4-simplified-project-map-folders-layers-and-the-4-data-tables)
5. [Every File Explained Line by Line](#5-every-file-explained-line-by-line)
   - [5.1 `src/shopsphere_ab/parser.py`](#51-srcshopsphere_abparserpy)
   - [5.2 `src/shopsphere_ab/analysis.py`](#52-srcshopsphere_abanalysispy)
   - [5.3 `src/shopsphere_ab/bandits_and_nn.py`](#53-srcshopsphere_abbandits_and_nnpy)
   - [5.4 `src/shopsphere_ab/charts.py` and Saved Outputs](#54-srcshopsphere_abchartspy-and-saved-outputs)
   - [5.5 `outputs/dashboard.html` and `vercel.json` (Live Website)](#55-outputsdashboardhtml-and-verceljson-live-website)
   - [5.6 `scripts/build_simple_notebook.py` and `notebooks/shopsphere_simple_submission.ipynb`](#56-scriptsbuild_simple_notebookpy-and-notebooksshopsphere_simple_submissionipynb)
   - [5.7 `tests/test_analysis.py`](#57-teststest_analysispy)
6. [Step-by-Step Setup and Run Guide (Windows, Linux, Google Colab)](#6-step-by-step-setup-and-run-guide-windows-linux-google-colab)
7. [Cookbook: How to Edit Code and Add New Features Yourself](#7-cookbook-how-to-edit-code-and-add-new-features-yourself)
8. [Professor Q&A Bank (All 8 Rubric Questions + 10 Tough Follow-Ups)](#8-professor-qa-bank-all-8-rubric-questions--10-tough-follow-ups)
9. [Live Hackathon Demo Playbook and Common Mistakes](#9-live-hackathon-demo-playbook-and-common-mistakes)

---

## 1. Purpose of the Research, What We Found, How This Helps, and Raw Log Dictionary

### 1.1 Purpose of the Research
An online store called **ShopSphere** sells a kettle (`BC-K100`, BrewCraft Precision Pour-Over Kettle, Rs 4,499). They ran an A/B test on the kettle's product page:
- **Control page (old page):** Has one yellow button: **Add to Cart**.
- **Treatment page (new page):** Has two stacked buttons: **Add to Cart** plus a new orange button: **Buy Now**.

We were given two Nginx web server log files containing `5,000` click lines each (`10,000` total lines). The purpose of this research was to answer three real engineering and business questions before ShopSphere decides whether to roll Buy Now out to all shoppers:
1. **Who actually picks Buy Now?** On the new page, do Mobile Safari visitors pick Buy Now more often than other visitors, and is that driven by the browser or simply by iPhone ownership?
2. **Does Buy Now hurt server speed or reliability?** Does adding a second checkout button slow down response times or increase HTTP errors?
3. **What can we NOT prove from these logs?** Because the logs only record button clicks (`4,200` clicking visitors per page) and never record total product-page views or completed purchases, can anyone honestly claim Buy Now increased overall conversion or revenue?

### 1.2 What We Found (Verified Numbers)
1. **Mobile Safari vs Everyone Else:** On the treatment page (`4,200` unique visitors), `210` clicked Buy Now (`5.00%`). Mobile Safari visitors chose Buy Now **`14.93%`** of the time (`20/134`) vs **`4.67%`** (`190/4,066`) for everyone else (`+10.25 pp`, `3.19x` relative rate, Fisher `OR = 3.579`, `p = 7.89e-6`).
2. **Same-Phone iPhone Natural Check:** Comparing only iPhone users inside the treatment log ruled out the "rich iPhone owner" excuse: `iOS Safari` hit **`14.93%`** (`20/134`) while `iOS Chrome` sat at **`4.29%`** (`6/140`), a **`3.48x` gap** (`p = 0.00335`) on the exact same Apple hardware. Meanwhile, `Windows desktop chrome` was only **`1.64%`** (`4/244`).
3. **Hidden `1.94x` Server Slowdown:** Overall treatment speed looked normal (`0.080s` median vs `0.075s` control) because `95%` of clicks were still Add to Cart. Splitting by endpoint showed `/api/v1/checkout/buy-now/BC-K100` took **`0.149s` median (`1.94x` slower** than `0.077s` Add to Cart), and slow requests over half a second (`> 0.5s`) **doubled** (`106` in treatment vs `53` in control).
4. **100% Repeat-Click Consistency:** `736` treatment visitors clicked 2 to 4 times (`800` extra clicks), and **`0` out of `736` ever switched buttons**.
5. **ML Ceiling, Target Leakage, and Grokking:** Using strictly pre-click fields, `LogisticRegression` (`0.5625` ROC-AUC) beat `XGBoost` (`0.5457`), while standard linear regression (`LinearRegression`) produced `57` invalid negative probability predictions. Adding `request_time` jumped XGBoost to `0.8630` AUC because of **target leakage** (server speed happens after the click). A 1,200-epoch RTX 5070 grokking stress test (`outputs/grokking_and_bandit_results.json`) memorized training clicks to `0.9993` AUC while validation stayed at `0.4805`, proving noisy user clicks cannot be grokked.
6. **When Live Routing (Bandits) Wins:** When slow checkouts carry a latency cost (`lambda = 1.0` per second over `100ms`), Thompson Sampling (`12.14` net utility) beats showing Buy Now to 100% of users (`2.27`) by **`5.3x`** by hiding Buy Now on low-uptake segments like Windows Chrome.

### 1.3 How This Helps ShopSphere
1. **Stops a Bad Blind Rollout:** Prevents leadership from shipping a feature globally based on click-only logs where the page-view denominator and completed orders are missing.
2. **Gives Backend Engineering an Exact Target:** Pinpoints that `/api/v1/checkout/buy-now` needs latency tuning (`149ms` median -> `~77ms`) before scaling traffic, even though HTTP `201` success rates look healthy.
3. **Defines the Next Experiment & Selective Rollout Strategy:** Shows exactly what tracking to add (page-view impressions + order completions) and proves how contextual bandit routing protects checkout speed on low-uptake desktop traffic while preserving Buy Now for high-uptake Mobile Safari users.

---

### 1.4 One Real Log Line & Complete Raw Log Dictionary

Here is line 4 from `data/treatment_add_to_cart_buy_now_access.log`:

```text
198.51.100.248 - - [01/Aug/2026:02:40:04 +0530] "POST /api/v1/checkout/buy-now/BC-K100 HTTP/2.0" 201 240 "https://www.shopsphere.example/product/brewcraft-precision-pour-over-kettle/BC-K100" "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36" rt=0.179 request_id=729b6035b12720e88817f5ba visitor_id=v_0f790aa0bcd7ec01 experiment=cart_button_v1 variant=treatment device=desktop browser=chrome cta=buy_now
```

| Raw Field | Example Value | What It Means | Known Before Click? |
| :--- | :--- | :--- | :---: |
| `ip` | `198.51.100.248` | Visitor IPv4 or IPv6 (`2001:db8:...`) address | Yes |
| `time` | `01/Aug/2026:02:40:04 +0530` | Date and time in India Standard Time (`+0530`) | Yes |
| `method` | `POST` | HTTP request type (`POST` = sending an action) | Yes |
| `path` | `/api/v1/checkout/buy-now/BC-K100` | Server route called | After click |
| `protocol` | `HTTP/2.0` | Network version (`HTTP/1.1`, `HTTP/2.0`, `HTTP/3.0`) | Yes |
| `status` | `201` | Server reply code (`201` OK, `400/409/429` client error, `500/502` server error) | **No (after click)** |
| `bytes` | `240` | Response size in bytes | **No (after click)** |
| `referrer` | `https://www.shopsphere.example/...` | Kettle page URL | Yes |
| `user_agent` | `Mozilla/5.0 (Macintosh; ...)` | Browser self-description string (reveals OS + phone model) | Yes |
| `rt` (`request_time`) | `0.179` | Server stopwatch time in seconds | **No (after click)** |
| `request_id` | `729b6035b12720e88817f5ba` | Unique ID for this click | **No (after click)** |
| `visitor_id` | `v_0f790aa0bcd7ec01` | Visitor ID | Yes |
| `experiment` | `cart_button_v1` | A/B test name | Yes |
| `variant` | `treatment` | `control` or `treatment` | Yes |
| `device` | `desktop` | `mobile` or `desktop` | Yes |
| `browser` | `chrome` | `chrome`, `safari`, `opera`, `uc_browser`, `edge`, `firefox`, `samsung_internet`, `brave`, `other` | Yes |
| `cta` (optional) | `buy_now` | Button clicked (`buy_now` or `add_to_cart`; missing in Control log) | **Target label** |

Plus **8 helper columns** created inside `parser.py`: `timestamp` (UTC), `ist_date`, `ist_hour`, `ist_dayofweek`, `operating_system`, `is_ipv6`, `is_http_success`, `is_buy_now`, `is_mobile_safari`.

---

## 2. The 7 First-Principles Ideas Behind Every Check

1. **Count people, not button mashes:** `5,000` clicks came from `4,200` people (`736` treatment visitors clicked 2-4 times). Sort by time and keep each person's **first click**.
2. **The "paper slips in a hat" luck check:** Put `4,200` slips in a hat (`210` Buy Now, `3,990` Add to Cart) and pull `134` blindfolded. Getting `20` or more Buy Now slips by luck happens `7.89` times in a million (`fisher_exact`).
3. **Test your own excuse on the same phone:** Comparing only iPhone users (`iOS Safari 14.93%` vs `iOS Chrome 4.29%`) rules out "iPhone owners spend faster."
4. **Check the stopwatch per button:** Separating endpoints catches Buy Now's `1.94x` slowdown (`149ms` vs `77ms`) and doubled `>500ms` slow requests (`106` vs `53`).
5. **Predict without peeking at the stopwatch:** Pre-click features hit `0.5625` AUC; adding `request_time` fakes `0.8630` AUC by cheating with post-click speed.
6. **Live ON/OFF scoreboard (Thompson Sampling):** When slow checkouts cost `lambda = 1.0` per second over `100ms`, hiding Buy Now on weak segments (`Windows | chrome`, `1.64%`) beats showing it everywhere (`12.14` vs `2.27`).
7. **Bounds for missing page views:** Without total page-view counts, `4,200` clickers per arm cannot prove whether total conversion went up or down.

---

## 3. Python, Pandas, Regex, ML, and JavaScript Cheat Sheet (From Zero)

- **`Path("data/file.log")`:** Cross-platform path handling (works on Windows `\` and Linux `/`).
- **`@dataclass(frozen=True)` (`parser.py:29`):** Read-only container class (`ExperimentDatasets`) holding our 4 tables cleanly.
- **`re.compile(r"...")` (`parser.py:15`):** Regex template: `^` start, `$` end, `\S+` non-spaces, `\d+` digits, `(?P<name>...)` named field, `(?: ...)?` optional block (for Control's missing `cta=`).
- **`lambda s: ...`:** Tiny one-line function, e.g. `lambda s: s.quantile(0.95)` computes the 95th percentile of column `s`.
- **`set(a) & set(b)`:** Items appearing in both sets (`0` visitors crossed between Control and Treatment).
- **`df.sort_values("timestamp").drop_duplicates(["variant", "visitor_id"], keep="first")`:** Keeps each visitor's chronological first click.
- **`df.groupby(...).agg(...)` & `pd.crosstab(...)`:** Splits a table into buckets, summarizes each bucket, or builds 2D frequency grids.
- **`StratifiedKFold(n_splits=5)` + `Pipeline` + `ColumnTransformer`:** Splits data into 5 equal `5%`-positive folds and guarantees `OneHotEncoder` + `StandardScaler` never peek at test folds.
- **`cross_val_predict(..., method="predict_proba")[:, 1]`:** Runs 5-fold CV so every row gets an honest probability (`0.0` to `1.0`) for class `1` (`buy_now`) from a model that never trained on that row.
- **`nn.Module` + `zero_grad` / `loss.backward` / `step`:** PyTorch training loop: clear old gradients -> predict & score error -> compute weight derivatives -> nudge weights.
- **Browser JS (`dashboard.html`):** `document.getElementById("lam-slider").addEventListener("input", updateBandit)` re-runs `updateBandit()` immediately whenever you drag a slider.

---

## 4. Simplified Project Map: Folders, Layers, and the 4 Data Tables

```text
shopsphere-ab-forensics/
|-- data/
|   |-- control_add_to_cart_access.log             # 5,000 raw control click lines
|   +-- treatment_add_to_cart_buy_now_access.log   # 5,000 raw treatment click lines
|-- src/shopsphere_ab/
|   |-- __init__.py                                # Exports DEFAULT_*_LOG and load_experiment_datasets
|   |-- parser.py                                  # Layer 1: Log parsing, OS extraction, 1st-click dedup
|   |-- analysis.py                                # Layer 2: All stats checks, ML + leakage check, missing views
|   |-- bandits_and_nn.py                          # Layer 2: Simple PyTorch net, Thompson Sampling sweep, latency model
|   +-- charts.py                                  # Layer 3: Renders dark-theme PNG charts into outputs/charts/
|-- scripts/
|   +-- build_simple_notebook.py                   # Generates notebooks/shopsphere_simple_submission.ipynb
|-- notebooks/
|   +-- shopsphere_simple_submission.ipynb         # Clean 6-cell standalone Colab/class submission notebook
|-- outputs/
|   |-- analysis_results.json                      # Saved outputs from analysis.py
|   |-- gpu_training_results.json                  # Saved RTX 5070 7-model & backprop benchmark (ChaosForce)
|   |-- grokking_and_bandit_results.json           # Saved 1,200-epoch grokking test + bandit frontier (ChaosForce)
|   |-- dashboard.html                             # Live interactive website (https://shopsphereforensics.vercel.app)
|   +-- charts/01..06_*.png                        # All 6 PNG figures served by dashboard.html
|-- tests/
|   +-- test_analysis.py                           # Automated pytest suite verifying data, stats, NN, bandits, docs
|-- docs/
|   +-- FIRST_PRINCIPLES_GUIDE.md                  # This complete handbook
|-- vercel.json                                    # Routes / -> /outputs/dashboard.html and /charts/* -> /outputs/charts/*
|-- .vercelignore                                  # Keeps Vercel static deploys fast (uploads outputs/ only)
|-- README.md                                      # GitHub front page
+-- LINKEDIN_POST.md                               # Ready-to-post summary
```

### The 4 Tables Inside `ExperimentDatasets` (`parser.py:29-37`)

| Attribute | Rows | What It Is |
| :--- | :---: | :--- |
| `control_clicks` | `5,000` | Every row from Control log, `cta` filled as `"add_to_cart"` |
| `treatment_clicks` | `5,000` | Every row from Treatment log (`4,750` `add_to_cart`, `250` `buy_now`) |
| `combined_clicks` | `10,000` | Both logs stacked together (used for server speed checks) |
| `treatment_visitors` | `4,200` | First chronological click of each unique Treatment visitor (`134` Mobile Safari, `4,066` Other) |

---

## 5. Every File Explained Line by Line

### 5.1 `src/shopsphere_ab/parser.py`

**What it is for:** Turns 10,000 raw text lines into clean tables once so every other module uses identical data.
- **`PROJECT_ROOT`, `DEFAULT_*_LOG` (`lines 10-12`):** Uses `Path(__file__).resolve().parents[2]` to find the repo root on any OS.
- **`NGINX_LOG_PATTERN` (`lines 14-24`):** Strict full-line regex with named groups and an optional `(?: cta=(?P<cta>[a-z_]+))?$` tail so Control (no `cta=`) and Treatment (`cta=...`) both parse with `0` unparsed rows.
- **`extract_operating_system` (`lines 39-52`):** Checks `"iPhone"` / `"iPad"` -> `"iOS"` and `"Android"` -> `"Android"` *before* `"Linux"` because Android user agents include `"Linux; Android"`.
- **`read_nginx_log` (`lines 55-89`):** Parses lines, converts `status`/`bytes`/`request_time`/`timestamp`, fills Control's missing `cta` with `"add_to_cart"`, computes `ist_date`/`ist_hour`/`ist_dayofweek` in `Asia/Kolkata`, and adds boolean flags (`is_ipv6`, `is_http_success`, `is_buy_now`, `is_mobile_safari`).
- **`load_experiment_datasets` (`lines 92-119`):** Loads both files, stacks into `combined_clicks`, sorts chronologically (`kind="mergesort"`), runs `.drop_duplicates(["variant", "visitor_id"], keep="first")`, slices `treatment_visitors`, and tags `"Mobile Safari"` vs `"Other visitors"`.

---

### 5.2 `src/shopsphere_ab/analysis.py`

**What it is for:** All statistical, causal, speed, Bayesian, ML leakage, and missing-denominator checks in one clean ~225-line file.

1. **`wilson_ci(successes, trials)` (`lines 32-45`):**
   - **Why we need it:** Normal error bars (`p +/- 1.96*SE`) collapse to `0% to 0%` when a small group has `0/5` clicks. Wilson pulls tiny counts slightly toward 50% so small-sample uncertainty stays realistic (`0.0% to 43.45%` for `0/5`).
   - **Exact formula:**
     ```text
     Let p = k / n and z = 1.96 (z^2 = 3.84)
     center = (p + z^2 / (2 * n)) / (1 + z^2 / n)
     margin = z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n) / (1 + z^2 / n)
     Range = [center - margin, center + margin]
     ```
2. **`check_baseline(datasets)` (`lines 48-85`):**
   - Checks `5,000` rows per arm, `4,200` unique visitors per arm, `0` crossover (`len(ctrl_ids & treat_ids)`), `5.00%` overall Buy Now, `14.93%` Mobile Safari vs `4.67%` Other (`+10.25 pp`, `3.19x`), and runs `fisher_exact` (`OR = 3.579, p = 7.89e-6`).
   - **Exact formulas:**
     ```text
     Rate (%)      = (Buy Now visitors / Total visitors in group) * 100 -> 20 / 134 = 14.93% vs 190 / 4,066 = 4.67%
     Diff (pp)     = 14.93 - 4.67 = +10.25 pp
     Relative Rate = 14.93 / 4.67 = 3.19x
     Fisher OR     = (Safari_Buy * Other_Cart) / (Safari_Cart * Other_Buy) = (20 * 3,876) / (114 * 190) = 3.579
     ```
3. **`check_repeats_and_ios(datasets)` (`lines 88-131`):**
   - **Repeat-click check:** Finds `736` repeat visitors in treatment and confirms `0` switched buttons (`unique_ctas > 1` is `0`).
   - **Same-phone iOS check:** Isolates `operating_system == "iOS"` and `device == "mobile"`. Compares `safari` (`14.93%`) vs `chrome` (`4.29%`) via `fisher_exact` (`OR = 3.918`, `p = 0.00335`), ruling out simple iPhone ownership bias.
   - **Segment Wilson table:** Computes `rate_pct` and `wilson_ci` across every OS + device + browser cell.
4. **`check_server_speed(datasets)` (`lines 134-159`):**
   - Splits `request_time` by `["variant", "cta"]`: Buy Now (`0.149s` median) is **`1.94x` slower** than Treatment Add to Cart (`0.077s`), and `>500ms` slow spikes doubled (`106` treatment vs `53` control). Uses `mannwhitneyu` (rank-based test immune to 4.7s outliers).
   - **Exact formulas:**
     ```text
     Median Ratio     = median(Buy Now rt) / median(Add to Cart rt) = 0.149s / 0.077s = 1.94x
     Slow Spike Count = sum(request_time > 0.5s) -> 106 Treatment vs 53 Control
     ```
5. **`check_bayesian_and_shrinkage(datasets)` (`lines 162-198`):**
   - Draws `100,000` Beta samples (`P(Safari > Other) = 0.99999`, `95%` credible lift `[5.16, 17.25]` pp).
   - Blends every `(device, browser)` group with `40` imaginary visitors at the global `5%` average so tiny noisy cells (`desktop | safari`, `0/5`) shrink toward `4.44%` while big cells (`mobile | chrome`, `n=2,961`) barely move.
   - **Exact formula:**
     ```text
     alpha_0 = 0.05 * 40 = 2 (total imaginary pool +40)
     Adjusted Rate = (2 + k) / (40 + n)
     Example 0/5 -> (2 + 0) / (40 + 5) = 4.44%
     ```
6. **`check_models_and_leakage(datasets)` (`lines 201-245`):**
   - Benchmarks 5-fold CV `LogisticRegression` (`0.5625` AUC) vs `XGBClassifier` (`0.5457` AUC) on strictly pre-click fields (`device`, `browser`, `operating_system`, `protocol`, `ist_hour`, `ist_dayofweek`, `is_ipv6`).
   - Shows `LinearRegression` (OLS) produces `57` invalid negative probability predictions (`< 0`).
   - Shows adding post-click `request_time` fakes `0.8630` AUC (**target leakage**).
7. **`check_missing_page_views()` & `run_all_checks()` (`lines 248-270`):**
   - Computes the `5 x 5` unknown page-view CTR matrix (`-11.6 pp` to `+11.6 pp`) and saves everything to `outputs/analysis_results.json`.
   - **Exact formulas:**
     ```text
     CTR (%)           = (4,200 / Assumed Page Views) * 100
     Implied Lift (pp) = Treatment CTR - Control CTR
     ```

---

### 5.3 `src/shopsphere_ab/bandits_and_nn.py`

**What it is for:** Minimal, clean PyTorch neural net, Thompson Sampling bandit sweep, and latency regression (`~120` lines total).

1. **`build_pre_click_features(df)` (`lines 24-37`):** Extracts `device`, `browser`, `operating_system`, `protocol`, `os_x_browser`, cyclical clock (`hour_sin`, `hour_cos` so `23:00` sits next to `00:00`), `is_weekend`, `is_ipv6`.
2. **`train_simple_nn(treatment_visitors, epochs=80)` (`lines 40-71`):** Runs a 2-layer PyTorch net (`Linear(D -> 32) -> SiLU -> Dropout(0.25) -> Linear(32 -> 1)`) across 5 CV folds with `AdamW(lr=5e-3)`, `BCEWithLogitsLoss`, `loss.backward()`, and `clip_grad_norm_(..., 1.0)`.
3. **`run_bandit_sweep(treatment_visitors)` (`lines 79-104`):** Sweeps `lambda_penalty` across `[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]`. At `lambda = 1.0`, Thompson Sampling (`12.14`) beats Static 100% (`2.27`).
   - **Exact formula:**
     ```text
     For each visitor shown Buy Now:
     reward = buy_now (1 or 0) - lambda * max(0, request_time - 0.10)
     Dashboard rule: extra_delay = 0.149s - 0.100s = 0.049s -> SHOW BUY NOW when (Segment Rate - lambda * 0.049) > 0
     ```
4. **`predict_server_latency(combined_clicks)` (`lines 99-128`):** Predicts `log1p(request_time)` across `10,000` requests using `Ridge` vs `XGBRegressor`.

---

### 5.4 `src/shopsphere_ab/charts.py` and Saved Outputs

- `src/shopsphere_ab/charts.py` regenerates the 4 analysis figures (`01_causal_within_ios_and_eb_shrinkage.png`, `02_sre_endpoint_latency_forensics.png`, `04_ml_benchmark_leakage_and_denominator_bounds.png`, and `07_ols_vs_logistic_and_all_models.png`) and embeds `docs/FIRST_PRINCIPLES_GUIDE.md` into the second tab of `outputs/dashboard.html`.
- `outputs/` also retains the verified ChaosForce RTX 5070 artifacts (`outputs/gpu_training_results.json`, `outputs/grokking_and_bandit_results.json`, `03_bayesian_posterior_and_sequential_peeking.png`, `05_gpu_training_results.png`, `06_grokking_and_bandit_frontier.png`) served by the live Vercel dashboard (`charts/01..07_*.png`).

---

### 5.5 `outputs/dashboard.html` and `vercel.json` (Live Website)

Hosted live at **https://shopsphereforensics.vercel.app**:
- **`vercel.json`:** Rewrites `/` -> `/outputs/dashboard.html` and `/charts/(.*)` -> `/outputs/charts/$1`.
- **`.vercelignore`:** Excludes `data/`, `src/`, `docs/`, `tests/`, `notebooks/` so Vercel deploys only the static site and PNGs.
- **`outputs/dashboard.html`:**
  - Top **"Purpose, Findings & How This Helps"** 3-card summary + 4 KPI cards.
  - **JavaScript `updateBandit()` (`lines 221-238`):** Uses `segments` (`extraLat: 0.049` = Buy Now `0.149s` median minus `0.100s` threshold) and `frontier` table to flip weak groups like `Windows | chrome` between `SHOW BUY NOW` and `HIDE BUY NOW` as you drag `lam-slider`.
  - **JavaScript `updateCTR()` (`lines 240-253`):** Computes `(4200 / views) * 100` for Control and Treatment page-view sliders.
  - **Gallery:** Displays all 6 PNG charts.

---

### 5.6 `scripts/build_simple_notebook.py` and `notebooks/shopsphere_simple_submission.ipynb`

Standalone 6-cell Google Colab / Jupyter notebook (requires zero `src/` imports):
1. **Cell 1:** Parses logs, extracts `os`, deduplicates to 1st click (`4,200` per arm, `0` crossover).
2. **Cell 2:** Prints Mobile Safari (`14.93%`) vs Other (`4.67%`), runs `fisher_exact` (`OR = 3.579, p = 7.89e-6`), and draws zero-based bar chart (`ylim(0, 18)`).
3. **Cell 3:** Same-phone iPhone check (`14.93%` vs `4.29%`, `p = 0.0033`) + per-button latency (`0.149s` vs `0.077s`).
4. **Cell 4:** `LogisticRegression` (`0.5718`) vs `XGBClassifier` (`0.5647`) + `request_time` leakage demo (`0.8436`).
5. **Cell 5:** 15-line Thompson Sampling loop at `lambda = 1.0` (`12.14` vs `2.27`).
6. **Cell 6:** Plain-English answers to all 8 prof questions.

---

### 5.7 `tests/test_analysis.py`

Runs 3 clean `pytest` tests verifying:
1. Log integrity (`0` unparsed, `4,200` visitors/arm, `0` crossover, Fisher `OR ~ 3.579`, `p < 1e-5`).
2. `736` repeaters with `0` CTA switches, `14.93%` vs `4.29%` iOS split, `1.94x` latency ratio, `106` vs `53` slow spikes, Bayesian `P > 0.999`, LogReg > `0.54`, leaked XGBoost > `0.84`, OLS negatives > `0`.
3. PyTorch `train_simple_nn` (`0.50 <= AUC <= 0.75`), Thompson Sampling beating Static 100% at `lambda = 1.0`, and zero Unicode em/en dashes in all `.md` docs.

---

## 6. Step-by-Step Setup and Run Guide (Windows, Linux, Google Colab)

### Windows PowerShell
```powershell
cd E:\shopsphere-ab-forensics
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.analysis
E:\Python312\python.exe -m shopsphere_ab.bandits_and_nn
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/ -v
Start-Process outputs\dashboard.html
```

### Linux / macOS
```bash
cd /mnt/e/shopsphere-ab-forensics
export PYTHONPATH=src
python3 -m shopsphere_ab.analysis
python3 -m shopsphere_ab.charts
python3 -m pytest tests/ -v
```

### Google Colab
Upload `notebooks/shopsphere_simple_submission.ipynb` to `https://colab.research.google.com`, click **Runtime -> Run all**, and upload both `data/*.log` files when Cell 1 prompts.

---

## 7. Cookbook: How to Edit Code and Add New Features Yourself

1. **Extract a new raw log column (example: `is_http3`):**
   Add `clicks["is_http3"] = clicks["protocol"] == "HTTP/3.0"` inside `read_nginx_log` in `src/shopsphere_ab/parser.py`. Every check in `analysis.py` and `bandits_and_nn.py` gets it automatically.
2. **Add a new check function to `analysis.py`:**
   Write `def check_http3(datasets: ExperimentDatasets) -> dict[str, Any]: ...`, call it inside `run_all_checks()`, and assert on it in `tests/test_analysis.py`.
3. **Add a pre-click ML feature without cheating:**
   Add it inside `build_pre_click_features()` in `src/shopsphere_ab/bandits_and_nn.py`. Never add `request_time`, `status`, `bytes`, or `request_id` when predicting `buy_now`.
4. **Change the bandit reward rule:**
   Edit `rewards = buy_now - lam * extra_lat` in `src/shopsphere_ab/bandits_and_nn.py`.
5. **Update the live Vercel dashboard:**
   Edit `outputs/dashboard.html`, then `git add outputs/dashboard.html && git commit -m "..." && git push`. Vercel redeploys `https://shopsphereforensics.vercel.app` automatically on every push to `master`.
6. **Rebuild and smoke-test the submission notebook:**
   ```powershell
   E:\Python312\python.exe scripts\build_simple_notebook.py
   Set-Location notebooks
   E:\Python312\python.exe -c "import matplotlib; matplotlib.use('Agg'); import nbformat; nb=nbformat.read('shopsphere_simple_submission.ipynb', as_version=4); ns={}; [exec(c.source, ns) for c in nb.cells if c.cell_type=='code']"
   ```

---

## 8. Professor Q&A Bank (All 8 Rubric Questions + 10 Tough Follow-Ups)

### The 8 Official Rubric Questions (Page 11 of Assignment Guide)
1. **What does one row represent?** One HTTP `POST` click request (Add to Cart or Buy Now), not a unique visitor and not a page view.
2. **Why 5,000 clicks but 4,200 visitors?** `736` treatment visitors clicked 2 to 4 times (`800` extra clicks).
3. **Why keep only the first CTA click?** Users were split by `visitor_id`, so keeping 1 click per visitor prevents repeat clickers from distorting counts or breaking independence in Fisher's exact test.
4. **Overall Buy Now percentage in treatment:** `210 / 4,200` = **`5.00%`**.
5. **Mobile Safari vs other visitors:** **`14.93%`** (`20/134`) vs **`4.67%`** (`190/4,066`) -> `+10.25 pp`, `3.19x`. Most Mobile Safari users (`85.07%`) still clicked Add to Cart.
6. **What does `p < 0.05` suggest?** Fisher `p = 7.89e-6` means seeing a difference this large by random sampling luck alone happens `< 8` times in a million. It does not prove causation or business profit.
7. **Why does this not prove Safari caused it?** Visitors were randomized to page version, not browser. Self-selected Safari users may differ in Apple Pay setup or buying habits.
8. **Extra data needed for product-page conversion:** Page-view exposure logs (including non-clickers) plus completed purchase records linked by `visitor_id`.

### 10 Tough Follow-Up Questions (Zero Jargon + Exact Words to Present)

Each answer below explains **What it is**, **Why we need it**, and **Exact words to say out loud** if the professor asks.

1. **Why not just "rich iPhone owners"?**
   - **What/Why:** Critics could say iPhone buyers just click Buy Now more than Android buyers, regardless of browser. So we checked *only* iPhone users (`iOS`). Inside iPhones, Safari clicked Buy Now **`14.93%`** (`20/134`) vs Chrome **`4.29%`** (`6/140`), `p = 0.00335`.
   - **Say out loud:** *"To rule out 'iPhone users just spend faster,' we compared Safari vs Chrome on the exact same iPhone hardware. Safari was still 3.5x higher (14.93% vs 4.29%), so the difference sits inside the browser experience, not the phone."*

2. **How did you catch the server slowdown?**
   - **What/Why:** Looking at overall speed hid the problem (`0.080s` vs `0.075s`) because `95%` of clicks still hit `Add to Cart`. When we split the stopwatch by button, `/api/v1/checkout/buy-now` took **`149ms` median (`1.94x` slower than `77ms`)**, and requests slower than half a second (`> 0.5s`) doubled (`106` vs `53`). We used **Mann-Whitney U** (lining speeds up from fastest to slowest instead of averaging) so one `4.7s` glitch does not distort the test.
   - **Say out loud:** *"Overall latency looked fine because 95% of clicks were still Add to Cart. Once we split latency by endpoint, Buy Now was 1.94x slower at the median and slow >500ms spikes doubled from 53 to 106."*

3. **Did repeat clickers ever switch buttons?**
   - **What/Why:** `736` visitors clicked 2 to 4 times (`800` extra clicks). We checked whether anyone clicked `Add to Cart` first and then changed their mind to `Buy Now`. **`0` out of `736` switched**. So keeping each person's first click (`keep='first'`) or last click (`keep='last'`) gives the exact same rates.
   - **Say out loud:** *"736 visitors clicked more than once, and zero of them ever switched buttons. Deduplicating to one click per visitor prevents double-counting without changing the rates."*

4. **Why Wilson CIs (`wilson_ci`) instead of normal error bars?**
   - **What it is:** Think of Desktop Safari, which only had `5` visitors and `0` Buy Now clicks (`0/5 = 0%`). Does `0/5` prove `0%` of Desktop Safari users on earth would ever buy? No, you only asked 5 people!
   - **Why standard textbook error bars break:** The basic formula computes `p * (1 - p)`. When `p = 0`, `0 * 1 = 0`, so it reports **`0.0% to 0.0%`** - pretending 5 people gave you 100% certainty. Wilson adds a tiny mathematical buffer (like adding ~2 imaginary yeses and ~2 imaginary nos), stretching `0/5` to an honest **`0% to 43%`** uncertainty range while leaving huge groups (`n = 2,961`) practically untouched.
   - **Say out loud:** *"When a small group has 0 clicks out of 5 visitors, standard error bars collapse to 0% to 0% and fake 100% certainty. Wilson intervals keep small groups honest by widening the uncertainty range (`0% to 43%`) instead of trusting 5 rows."*

5. **Why did Logistic Regression (`0.5625`) beat XGBoost (`0.5457`)?**
   - **What the score (`ROC-AUC`) means:** Imagine picking 1 `Buy Now` shopper and 1 `Add to Cart` shopper at random. How often does the model score the `Buy Now` shopper higher? `0.50` = pure coin flip; `1.00` = psychic perfection. Both models scored **`0.55-0.56`** (barely better than flipping a coin), proving logs alone lack intent data like cart value or user history.
   - **How the two models think differently:**
     - **Logistic Regression (simple scorecard):** Starts at a baseline and adds simple points (`+ points for Safari`, `- points for Windows Chrome`). Every single one of the `4,200` rows helps tune those few simple weights cleanly.
     - **XGBoost (nested flowchart):** Asks chained IF-questions (`IF mobile -> IF Safari -> IF iOS -> IF evening -> IF IPv6`). With only `210` total `Buy Now` clicks in the whole file, chopping `210` people into tiny flowchart sub-boxes just memorizes random luck instead of general patterns.
   - **Say out loud:** *"Using only pre-click fields, both models barely beat a coin flip (~0.56 AUC), showing web logs don't capture shopping intent. Simple Logistic Regression beat XGBoost (`0.5625` vs `0.5457`) because a simple weighted scorecard generalizes better when you only have 210 positive clicks, whereas tree splits overfit tiny buckets."*

6. **Why not standard Linear Regression (`LinearRegression` / OLS)?**
   - **What/Why:** Standard straight-line regression tries to fit a flat line that shoots past `0%` and `100%`. On low-click segments, it predicted **`57` impossible negative probabilities** (e.g., `-3%` chance of clicking). Logistic Regression wraps the score in an S-curve so every prediction stays strictly between `0%` and `100%`.
   - **Say out loud:** *"Linear Regression predicted 57 negative click probabilities, which makes no sense. Logistic Regression keeps every prediction inside 0% to 100%."*

7. **How could someone fake an `0.86` AUC model?**
   - **What/Why (Target Leakage):** If you accidentally leave `request_time` (server speed) in the model's inputs, XGBoost jumps from `0.5457` to **`0.8630` AUC**. Not because it learned who wants Buy Now, but because **Buy Now hits a `1.94x` slower endpoint *after* the click**! It is like predicting whether someone ordered pizza by timing how long the kitchen took to bake it.
   - **Say out loud:** *"If you include server `request_time`, XGBoost jumps to `0.86` AUC - not from predicting customer intent, but by peeking at the slower Buy Now server endpoint after the click already happened."*

8. **Why does "Grokking" fail on human click data?**
   - **What/Why:** Grokking happens on math puzzles where an exact hidden formula exists: if you train a neural network long enough with strong weight penalties, it stops memorizing and discovers the hidden rule. On `1,200` training rounds (RTX 5070), our neural net memorized training clicks up to **`0.9993` AUC**, while unseen validation clicks stayed dead flat at **`0.4805` AUC** (random noise). Human clicks do not follow a secret deterministic math formula.
   - **Say out loud:** *"Grokking only works when data hides an exact mathematical formula. On real human clicks, training longer memorized the training set to 0.999 AUC while unseen visitors stayed at 0.48 AUC."*

9. **When do Bandits (`Thompson Sampling`) beat a fixed A/B rollout?**
   - **What/Why:** Think of each device-browser segment having a live ON/OFF scoreboard for `Buy Now`. Every time a slow Buy Now checkout hurts site speed (penalty `lambda >= 0.5` per second over `100ms`), Thompson Sampling quickly notices weak groups like `Windows | chrome` (`1.64%` uptake) cost more latency than they earn in clicks, so it stops showing Buy Now there while keeping it ON for `Mobile | safari` (`14.93%`). At `lambda = 1.0`, net utility rises `5.3x` (**`12.14` vs `2.27`**).
   - **Say out loud:** *"If slow checkouts carry zero cost, show Buy Now to everyone. Once checkout latency matters (`lambda >= 0.5`), Thompson Sampling hides Buy Now on low-uptake Windows Chrome traffic and preserves it for Mobile Safari, raising net utility 5.3x at `lambda = 1.0`."*

10. **What is the final decision?**
    - **What/Why:** Do **not** blindly roll out globally on click-only logs (`4,200` clickers per arm without total page views cannot prove conversion lift). First fix Buy Now backend speed (`149ms` -> `~77ms`), then log page-view impressions and completed purchases, and re-run cleanly.
    - **Say out loud:** *"Fix Buy Now backend latency first (`149ms` down to `~77ms`), add page-view and completed-order logging so we know the real denominator, and then re-test."*

---

## 9. Live Hackathon Demo Playbook and Common Mistakes

### 30-Second Pre-Flight
Open: (1) `https://shopsphereforensics.vercel.app` (or local `outputs/dashboard.html`), (2) `notebooks/shopsphere_simple_submission.ipynb`, (3) PowerShell at `E:\shopsphere-ab-forensics` with `$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"`.

### 5-Minute Live Demo Script
- **0:00-0:45 (Raw Logs):** `Get-Content data\control_add_to_cart_access.log -TotalCount 2` and `Get-Content data\treatment_add_to_cart_buy_now_access.log -TotalCount 2`. Point out missing `cta=` in Control, `rt=`, `visitor_id=`.
- **0:45-1:45 (Run Analysis + Tests Live):** Run `E:\Python312\python.exe -m shopsphere_ab.analysis` and `E:\Python312\python.exe -m pytest tests/ -v`.
- **1:45-3:00 (Run 6-Cell Notebook):** Click **Run All** on `shopsphere_simple_submission.ipynb` (~3s).
- **3:00-4:15 (Live Vercel Dashboard Sliders):** On `https://shopsphereforensics.vercel.app`, drag `lambda` to `1.5` (turns `Windows | chrome` red `HIDE BUY NOW`) and drag Page Views to `40k` vs `50k` (`-2.10 pp` lift).
- **4:15-5:00 (Decision):** Fix Buy Now endpoint speed -> log page views & orders -> run exposure-tracked re-test.

### 5 On-the-Spot Challenge Tweaks
1. **Keep LAST click:** Change `keep='first'` to `keep='last'` in Cell 1 -> rates stay `14.93%` vs `4.67%`.
2. **Full OS x Browser table:** `print(tv.groupby(["os", "device", "browser"])["buy_now"].agg(["count", "sum", lambda s: round(s.mean()*100, 2)]))`.
3. **HTTP status error rates by button:** `print(pd.crosstab([clicks["variant"], clicks["cta"]], clicks["status"]))`.
4. **Live 10,000-hat permutation loop:**
   ```python
   rng = np.random.default_rng(42)
   hat = np.array([1] * 210 + [0] * 3990)
   hits = sum(rng.choice(hat, size=134, replace=False).sum() >= 20 for _ in range(10_000))
   print(f"Lucky 20+ out of 10,000 draws: {hits}")
   ```
5. **Re-run PyTorch + Thompson Sampling sweep live:** `E:\Python312\python.exe -m shopsphere_ab.bandits_and_nn`.

### 6 Common Mistakes
1. Forgetting `sort_values("timestamp")` before `drop_duplicates(..., keep="first")`.
2. Fitting `OneHotEncoder`/`StandardScaler` outside CV folds.
3. Putting `request_time`, `status`, or `bytes` into Buy Now prediction (`0.86` leaked AUC).
4. Using accuracy on a 5% positive class (`95%` accuracy from guessing all zeros).
5. Trusting `0/5 = 0%` rates without Wilson CIs or shrinkage.
6. Forgetting `$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"`.
