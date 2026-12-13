# ShopSphere A/B Test: Complete Hand-Holding Engineering Handbook

This single document explains **everything** in `shopsphere-ab-forensics` from scratch. Nothing is left out or assumed. If you have never written Python, machine learning, statistics, or JavaScript before, you can still read this top to bottom, understand every file and line, run the demo live in front of your professor, answer every follow-up question, and edit or add features yourself.

---

## Table of Contents

1. [What This Project Is and Every Field in the Raw Logs](#1-what-this-project-is-and-every-field-in-the-raw-logs)
2. [The 7 First-Principles Ideas Behind Every Check](#2-the-7-first-principles-ideas-behind-every-check)
3. [Python, Pandas, Regex, ML, and JavaScript Cheat Sheet (From Zero)](#3-python-pandas-regex-ml-and-javascript-cheat-sheet-from-zero)
4. [Project Map: Folders, Import Layers, and the 5 Data Tables](#4-project-map-folders-import-layers-and-the-5-data-tables)
5. [Every File Explained Line by Line](#5-every-file-explained-line-by-line)
   - [5.1 `src/shopsphere_ab/parser.py`](#51-srcshopsphere_abparserpy)
   - [5.2 `src/shopsphere_ab/passes_core.py` (Passes 1 to 5)](#52-srcshopsphere_abpasses_corepy-passes-1-to-5)
   - [5.3 `src/shopsphere_ab/passes_advanced.py` (Passes 6 to 9)](#53-srcshopsphere_abpasses_advancedpy-passes-6-to-9)
   - [5.4 `src/shopsphere_ab/pipeline.py` (Pass 10 Orchestrator)](#54-srcshopsphere_abpipelinepy-pass-10-orchestrator)
   - [5.5 `src/shopsphere_ab/train_gpu_suite.py` (RTX 5070 Models, Backprop, Bandits)](#55-srcshopsphere_abtrain_gpu_suitepy-rtx-5070-models-backprop-bandits)
   - [5.6 `src/shopsphere_ab/grokking_and_bandit_sweep.py`](#56-srcshopsphere_abgrokking_and_bandit_sweeppy)
   - [5.7 `src/shopsphere_ab/charts.py` (All 6 PNG Charts)](#57-srcshopsphere_abchartspy-all-6-png-charts)
   - [5.8 `outputs/dashboard.html` (HTML, CSS, and JavaScript Simulators)](#58-outputsdashboardhtml-html-css-and-javascript-simulators)
   - [5.9 Notebooks and Builders (`scripts/` and `notebooks/`)](#59-notebooks-and-builders-scripts-and-notebooks)
   - [5.10 Automated Tests (`tests/test_ten_pass_forensics.py`)](#510-automated-tests-teststest_ten_pass_forensicspy)
6. [Step-by-Step Setup and Run Guide (Windows, Linux, Google Colab)](#6-step-by-step-setup-and-run-guide-windows-linux-google-colab)
7. [Cookbook: How to Edit Code and Add New Features Yourself](#7-cookbook-how-to-edit-code-and-add-new-features-yourself)
8. [Professor Q&A Bank (All 8 Rubric Questions + 10 Tough Follow-Ups)](#8-professor-qa-bank-all-8-rubric-questions--10-tough-follow-ups)
9. [Live Hackathon Demo Playbook and Common Mistakes](#9-live-hackathon-demo-playbook-and-common-mistakes)

---

## 1. What This Project Is and Every Field in the Raw Logs

An online store called **ShopSphere** sells a kettle (`BC-K100`, BrewCraft Precision Pour-Over Kettle, Rs 4,499). They ran an A/B test on the kettle's product page:

- **Control page (old page):** Has one yellow button: **Add to Cart**.
- **Treatment page (new page):** Has two stacked buttons: **Add to Cart** plus a new orange button: **Buy Now**.

Every time a visitor clicks a button, the store's Nginx web server writes **one line of text** to a log file. We have two raw files inside `data/`:
- `data/control_add_to_cart_access.log`: `5,000` lines (Control clicks)
- `data/treatment_add_to_cart_buy_now_access.log`: `5,000` lines (Treatment clicks)

Here is one real line from `data/treatment_add_to_cart_buy_now_access.log` (line 4):

```text
198.51.100.248 - - [01/Aug/2026:02:40:04 +0530] "POST /api/v1/checkout/buy-now/BC-K100 HTTP/2.0" 201 240 "https://www.shopsphere.example/product/brewcraft-precision-pour-over-kettle/BC-K100" "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36" rt=0.179 request_id=729b6035b12720e88817f5ba visitor_id=v_0f790aa0bcd7ec01 experiment=cart_button_v1 variant=treatment device=desktop browser=chrome cta=buy_now
```

### Complete Raw Log Dictionary (15 Raw Fields + 9 Derived Fields)

Every column you see in our Python tables comes directly from this dictionary:

| Raw Field | Example Value | What It Means | Available Before Click? |
| :--- | :--- | :--- | :---: |
| `ip` | `198.51.100.248` | Visitor's IP address (IPv4 or IPv6 like `2001:db8:...`) | Yes |
| `time` | `01/Aug/2026:02:40:04 +0530` | Date and time in India Standard Time (`+0530`) | Yes |
| `method` | `POST` | HTTP request type (`POST` = sending an action) | Yes |
| `path` | `/api/v1/checkout/buy-now/BC-K100` | Server URL called (`/cart/items/BC-K100` or `/checkout/buy-now/BC-K100`) | After click |
| `protocol` | `HTTP/2.0` | Network version (`HTTP/1.1`, `HTTP/2.0`, `HTTP/3.0`) | Yes |
| `status` | `201` | Server reply code (`201` = Created/OK, `400/409/429` = client error, `500/502` = server error) | **No (after click)** |
| `bytes` | `240` | Response size in bytes sent back by server | **No (after click)** |
| `referrer` | `https://www.shopsphere.example/product/...` | Page URL the visitor was on when clicking | Yes |
| `user_agent` | `Mozilla/5.0 (Macintosh; ...)` | Browser self-description string (reveals OS + phone model + Chrome version) | Yes |
| `rt` (`request_time`) | `0.179` | How many seconds the server took to answer (stopwatch time) | **No (after click)** |
| `request_id` | `729b6035b12720e88817f5ba` | Unique ID for this single click | **No (after click)** |
| `visitor_id` | `v_0f790aa0bcd7ec01` | Cookie/user ID for the person | Yes |
| `experiment` | `cart_button_v1` | Name of the A/B test | Yes |
| `variant` | `treatment` | Which page they got (`control` or `treatment`) | Yes |
| `device` | `desktop` | `mobile` or `desktop` | Yes |
| `browser` | `chrome` | `chrome`, `safari`, `opera`, `uc_browser`, `edge`, `firefox`, `samsung_internet`, `brave`, `other` | Yes |
| `cta` (optional) | `buy_now` | Which button was clicked (`buy_now` or `add_to_cart`; missing in Control log!) | **Target label** |

And here are the **9 extra columns** our `parser.py` computes from those raw fields:
1. `timestamp`: `time` converted to timezone-aware UTC datetime so Python can sort chronologically.
2. `ist_date`, `ist_hour`, `ist_dayofweek`: Calendar date, hour (`0..23`), and weekday (`0=Monday .. 6=Sunday`) in `Asia/Kolkata`.
3. `operating_system`: `iOS`, `Android`, `Windows`, `macOS`, `Linux`, or `Other` (parsed from `user_agent`).
4. `device_model`: Hardware tag like `iPhone_iOS_19_5`, `Android_SM-S938B`, `Windows_Desktop`, `Mac_Desktop`, `Linux_Desktop`.
5. `is_ipv6`: `True` if `ip` contains `:` (IPv6 address), `False` if IPv4.
6. `is_http_success`: `True` if `status` is between `200` and `299`.
7. `is_buy_now`: `True` if `cta == "buy_now"`.
8. `is_mobile_safari`: `True` if `device == "mobile"` and `browser == "safari"`.

### What Is Missing From the Logs?
People who opened the kettle page and left **without clicking either button** never trigger a `POST` request, so they are **not in these files**. Because we only see clickers (`4,200` in Control, `4,200` in Treatment) and do not know total page views or completed payments, we cannot measure true product-page conversion rate or sales revenue.

---

## 2. The 7 First-Principles Ideas Behind Every Check

Every fancy test or model in this project boils down to 7 common-sense moves:

1. **Count people, not button mashes:** Each file has `5,000` clicks from `4,200` unique visitors (`736` treatment visitors clicked 2 to 4 times). Sorting by time and keeping only each visitor's **first click** gives 1 row per person (`4,200` per arm, `0` people appearing in both arms).
2. **The "paper slips in a hat" luck check:** Put `4,200` slips in a hat (`210` Buy Now, `3,990` Add to Cart). Pull `134` slips blindfolded (matching Mobile Safari's size). Seeing `20` or more Buy Now slips by pure luck happens `7.89` times in a million (`p = 7.89e-6`). That proves the gap in this sample is not random luck.
3. **Test your own excuse on the same phone:** People guess "Safari is higher just because iPhones cost more." In `user_agent`, iPhone users used **both** Safari and Chrome:
   - iOS Mobile Safari: `20 / 134` = **`14.93%`**
   - iOS Mobile Chrome: `6 / 140` = **`4.29%`**
   Same hardware, **`3.48x` gap** (`p = 0.00335`). So it is not just iPhone wealth.
4. **Check the server stopwatch per button:** Treatment looks normal overall (`0.080s` median vs `0.075s` control) because `95%` of treatment clicks are still Add to Cart. Splitting by endpoint reveals `/api/v1/checkout/buy-now/BC-K100` takes **`0.149s` median** (**`1.94x` slower** than `0.077s` Add to Cart), and slow requests over half a second (`> 0.5s`) **doubled** (`106` in treatment vs `53` in control).
5. **Predict honestly without peeking at the stopwatch:** Using only info known *before* clicking, tuned `LogisticRegression` hits `0.5551` ROC-AUC (or `0.5718` in the simpler 5-feature notebook). Even a 1,200-epoch neural net on an RTX 5070 cannot get higher validation AUC (`0.4805` to `0.5148`) because `85%` of Mobile Safari users still click Add to Cart. Any model hitting `0.85+` AUC (`0.8592` in Pass 6, `0.8436` in the simple notebook) is **cheating** by reading `request_time` after the click.
6. **Live ON/OFF scoreboard (Bandits):** When slow checkouts carry a latency penalty (`lambda` per second over `0.10s`), showing Buy Now to low-uptake groups like `Windows | chrome` (`1.64%`) hurts net utility. At `lambda = 1.0`, Thompson Sampling turns Buy Now off on weak groups and beats showing it to 100% of users by **`5.3x`** (`12.14` vs `2.27`).
7. **Bounds for the missing page views:** Without total page-view counts, `4,200` clickers per arm could mean `+8.4 pp` lift, `0.0 pp`, or `-8.4 pp` depending on whether Control had more or fewer page views.

---

## 3. Python, Pandas, Regex, ML, and JavaScript Cheat Sheet (From Zero)

If you read the code and wonder what a strange keyword or symbol does, look it up right here:

### Python & Regex Building Blocks
- **`Path("data/file.log")` (`pathlib.Path`):** Safe cross-platform file paths that work on both Windows (`\`) and Linux (`/`).
- **`@dataclass(frozen=True)` (`parser.py:28`):** A simple read-only container class (`ExperimentDatasets`) that bundles our 5 tables together so functions cannot accidentally overwrite them.
- **`re.compile(r"...")` (`parser.py:15`):** Pre-builds a text template.
  - `^` = start of line, `$` = end of line.
  - `\S+` = one or more characters that are not a space.
  - `\d+` = one or more digits (`0-9`).
  - `[^\]]+` = one or more characters that are not `]`.
  - `(?P<ip>\S+)` = save the matched word under the name `"ip"`.
  - `(?: cta=(?P<cta>[a-z_]+))?` = optional block (because Control lines have no `cta=`).
- **`lambda s: ...`:** A tiny unnamed one-line function. For example, `lambda s: s.quantile(0.95)` takes a column `s` and returns its 95th percentile.
- **`set(a) & set(b)`:** Set intersection. Gives every ID that exists in **both** `a` and `b`. Used to prove `0` visitors crossed between Control and Treatment.

### Pandas Table Tricks
- **`pd.DataFrame(rows)`:** Turns a list of dictionaries into an Excel-like table.
- **`.astype(int)` / `.astype(float)`:** Converts text `"201"` into the real number `201` so Python can add and average it.
- **`.fillna("add_to_cart")`:** Replaces empty/missing cells (`NaN`) with `"add_to_cart"`.
- **`.sort_values("timestamp")` + `.drop_duplicates(subset=["variant", "visitor_id"], keep="first")`:** Sorts oldest-to-newest, then drops repeat clicks per person within each arm.
- **`df[df["variant"] == "treatment"]`:** Keeps only rows where `variant` equals `"treatment"`.
- **`df.groupby("group")["buy_now"].agg(...)`:** Splits the table into one bucket per group and runs summaries (`count`, `sum`, `mean`, `median`) inside each bucket.
- **`pd.crosstab(row_col, col_col)`:** Builds a 2D frequency count grid (contingency table) like `Mobile Safari` vs `Other` against `buy_now` vs `add_to_cart`.
- **`.loc[row_name, col_name]` vs `.iloc[row_index]`:** `.loc` looks up by label (`"Mobile Safari"`), while `.iloc` looks up by integer position (`0`, `1`, `2` used when slicing CV train/val index arrays).

### Scikit-Learn, XGBoost, and PyTorch Building Blocks
- **`StratifiedKFold(n_splits=5)`:** Splits `4,200` visitors into 5 equal chunks of `840` where **every chunk keeps the exact same `5%` share of Buy Now clicks**. Trains on 4 chunks, tests on the hidden 5th chunk, and rotates 5 times.
- **`OneHotEncoder(handle_unknown="ignore")`:** Converts text like `browser="safari"` into `0/1` columns (`browser_safari=1`, `browser_chrome=0`). `handle_unknown="ignore"` prevents crashes if a rare browser appears only in a test fold.
- **`StandardScaler()`:** Shifts numeric columns to mean `0` and standard deviation `1` so large numbers like `browser_major=152` do not drown out `0/1` flags.
- **`ColumnTransformer` + `Pipeline`:** Glues preprocessing (`OneHotEncoder` + `StandardScaler`) together with the model (`LogisticRegression` or `XGBClassifier`) so preprocessing **only learns from training folds**, never leaking test fold info.
- **`cross_val_predict(..., method="predict_proba")[:, 1]`:** Runs 5-fold CV and returns out-of-fold predicted probabilities (`0.0` to `1.0`) for class `1` (`buy_now`).
- **`roc_auc_score(y, probs)`:** Measures ranking quality (`0.50` = coin flip, `1.00` = perfect). Used instead of accuracy because `95%` of clicks are `0`.
- **`torch.tensor(..., device=DEVICE)`:** Moves a NumPy array onto the RTX 5070 GPU (`"cuda"`) as 32-bit floats (`float32`).
- **`nn.Module` (`TabularResNet`):** Defines a neural network blueprint (`__init__` creates layers; `forward(x)` defines how data flows through them).
- **The 4-line PyTorch training heartbeat (`train_gpu_suite.py:191-204`):**
  1. `optimizer.zero_grad()` (clear old gradient memory)
  2. `logits = model(x)` -> `loss = loss_fn(logits, y)` (make guess + measure error)
  3. `loss.backward()` (walk backward through layers to compute which way to nudge every weight)
  4. `optimizer.step()` (update weights)

### Browser HTML / JavaScript Building Blocks (`outputs/dashboard.html`)
- **CSS `:root { --bg: #0b0d12; }`:** Reusable color variables so the whole page shares one consistent dark theme.
- **`document.getElementById("lam-slider")`:** Grabs an HTML element (like a slider or text span) by its `id` so JavaScript can read its value or change its text.
- **`.addEventListener("input", updateBandit)`:** Tells the browser: "Every single time the user drags this slider, immediately run `updateBandit()`."
- **`.textContent` vs `.innerHTML`:** `.textContent` updates plain text (like `"12.14"`), while `.innerHTML` builds the table `<tr><td>...</td></tr>` rows dynamically.

---

## 4. Project Map: Folders, Import Layers, and the 5 Data Tables

```text
shopsphere-ab-forensics/
|-- data/
|   |-- control_add_to_cart_access.log             # 5,000 raw control click lines
|   +-- treatment_add_to_cart_buy_now_access.log   # 5,000 raw treatment click lines
|-- src/shopsphere_ab/
|   |-- __init__.py                                # Exports DEFAULT_*_LOG and load_experiment_datasets
|   |-- parser.py                                  # Layer 1: Log parsing, OS/model extraction, 1st-click dedup
|   |-- passes_core.py                             # Layer 2A: Passes 1 to 5
|   |-- passes_advanced.py                         # Layer 2A: Passes 6 to 9
|   |-- pipeline.py                                # Layer 3: Runs Passes 1-9 -> outputs/ten_pass_results.json
|   |-- train_gpu_suite.py                         # Layer 2B: GPU ML hill-climb, bandits, latency predictor
|   |-- grokking_and_bandit_sweep.py               # Layer 2B: 1,200-epoch grokking test + lambda frontier
|   +-- charts.py                                  # Layer 4: Generates 6 PNG charts in outputs/charts/
|-- scripts/
|   |-- build_simple_notebook.py                   # Generates notebooks/shopsphere_simple_submission.ipynb
|   +-- build_colab_notebook.py                    # Generates notebooks/shopsphere_10_pass_master_analysis.ipynb
|-- notebooks/
|   |-- shopsphere_simple_submission.ipynb         # Clean 6-cell standalone class submission notebook
|   +-- shopsphere_10_pass_master_analysis.ipynb   # Full 10-pass standalone Colab notebook
|-- outputs/
|   |-- ten_pass_results.json                      # Saved results from pipeline.py
|   |-- gpu_training_results.json                  # Saved RTX 5070 results from train_gpu_suite.py
|   |-- grokking_and_bandit_results.json           # Saved RTX 5070 grokking + frontier results
|   |-- dashboard.html                             # Interactive browser dashboard (zero build step)
|   +-- charts/01..06_*.png                        # All 6 generated dark-theme charts
|-- tests/
|   +-- test_ten_pass_forensics.py                 # 4 pytest tests verifying data, stats, ML, and docs
|-- docs/
|   +-- FIRST_PRINCIPLES_GUIDE.md                  # This complete handbook
|-- README.md                                      # Repo overview + embedded charts
+-- LINKEDIN_POST.md                               # Ready-to-post project summary
```

### Strict Downward Dependency Rule
Imports never loop backward:
- `parser.py` imports **zero** project files.
- `passes_core.py`, `passes_advanced.py`, `train_gpu_suite.py` import only `parser.py`.
- `grokking_and_bandit_sweep.py` imports `parser.py` and reuses `build_rich_features`, `TabularResNet`, `CAT_COLS`, `NUM_COLS`, `DEVICE` from `train_gpu_suite.py`.
- `pipeline.py` calls `parser.py` -> `passes_core.py` -> `passes_advanced.py`.
- `charts.py` reads the JSON files + `ExperimentDatasets` + `run_all_passes()`.

### The 5 Tables Inside `ExperimentDatasets` (`parser.py:29-37`)

| Attribute | Rows | Description |
| :--- | :---: | :--- |
| `control_clicks` | `5,000` | Every line from `control_add_to_cart_access.log`, `cta` filled as `"add_to_cart"` |
| `treatment_clicks` | `5,000` | Every line from `treatment_add_to_cart_buy_now_access.log` (`4,750` `add_to_cart`, `250` `buy_now`) |
| `combined_clicks` | `10,000` | `control_clicks` + `treatment_clicks` stacked together |
| `visitor_first_clicks` | `8,400` | Sorted by `timestamp` (`mergesort`), 1st click per `(variant, visitor_id)` (`4,200` ctrl + `4,200` treat) |
| `treatment_visitors` | `4,200` | Only `variant == "treatment"` from `visitor_first_clicks`, plus `visitor_group` (`"Mobile Safari"` vs `"Other visitors"`) |

---

## 5. Every File Explained Line by Line

### 5.1 `src/shopsphere_ab/parser.py`

1. **Lines 11-13 (`PROJECT_ROOT`, `DEFAULT_*_LOG`):** Uses `Path(__file__).resolve().parents[2]` to walk two folders up from `src/shopsphere_ab/parser.py` to the repo root, then points to `data/*.log`. Works identically on Windows and Linux without hardcoding `E:\...` or `/mnt/e/...`.
2. **Lines 15-25 (`NGINX_LOG_PATTERN`):** Compiles the regex matching every raw line. Because `(?: cta=(?P<cta>[a-z_]+))?$` is optional, both Control (no `cta=`) and Treatment (`cta=...`) parse with `0` errors.
3. **Lines 40-52 (`extract_operating_system`):** Checks `user_agent` substrings in order: `iPhone`/`iPad` -> `iOS`, `Android` -> `Android`, `Windows` -> `Windows`, `Macintosh` -> `macOS`, `Linux` -> `Linux`, else `Other`. (Checking `iPhone` and `Android` *before* `Linux` matters because Android user agents often contain `"Linux; Android 16"`!)
4. **Lines 55-71 (`extract_device_model`):** Pulls `iPhone_iOS_19_5` or `Android_SM-S938B` / `Android_V2407` / `Android_Pixel 9` from `user_agent` via regex.
5. **Lines 74-121 (`read_nginx_log`):** Loops through lines, collects `match.groupdict()`, casts `status`/`bytes`/`request_time`/`timestamp`, sets `.fillna("add_to_cart")`, converts UTC to `Asia/Kolkata` (`ist_date`, `ist_hour`, `ist_dayofweek`), and adds `is_ipv6`, `is_http_success`, `is_buy_now`, `is_mobile_safari`.
6. **Lines 124-161 (`load_experiment_datasets`):** Loads both files, concatenates into `combined_clicks`, sorts chronologically (`kind="mergesort"`), deduplicates to 1st click per `(variant, visitor_id)`, slices `treatment_visitors`, and returns `ExperimentDatasets`.

---

### 5.2 `src/shopsphere_ab/passes_core.py` (Passes 1 to 5)

- **`compute_wilson_interval(successes, trials)` (lines 15-32):** Computes a 95% binomial confidence interval that never goes below `0%` or breaks when `successes == 0` (unlike the naive `p +/- 1.96*SE` formula).
- **`compute_e_value(risk_ratio)` (lines 35-39):** Computes `RR + sqrt(RR * (RR - 1))`. Measures how strong an unmeasured confounder would need to be to explain away an observed risk ratio.
- **Pass 1 (`run_pass_1_baseline`, lines 45-112):**
  - Verifies `5,000` rows per arm, `4,200` unique visitors per arm, `0` crossover (`len(control_visitor_ids & treatment_visitor_ids)`).
  - Computes `5.00%` overall Buy Now (`210 / 4,200`), Mobile Safari `14.93%` (`20 / 134`) vs Other `4.67%` (`190 / 4,066`), `+10.25 pp` (`3.19x`).
  - Builds 2x2 table via `pd.crosstab(...).loc[["Mobile Safari", "Other visitors"], ["buy_now", "add_to_cart"]]` and runs `fisher_exact` (`OR = 3.579`, `p = 7.89e-6`).
  - Computes variant guardrails (`control`: `96.30%` HTTP success, `0.075s` median, `0.172s` p95; `treatment`: `96.12%` success, `0.080s` median, `0.2001s` p95).
- **Pass 2 (`run_pass_2_forensics`, lines 118-174):**
  - Filters `treatment_clicks` for `visitor_id` occurring `> 1` time (`736` repeat visitors: `674` clicked 2x, `60` clicked 3x, `2` clicked 4x; `3,464` clicked 1x).
  - Checks `unique_ctas > 1`: **`0` out of `736` ever switched CTA**. `26` started with a non-`201` error; median span between first and last click is `9.3` days.
  - Checks protocol mix (`HTTP/2.0` ~`88%` to `91%`) and IPv6 vs IPv4 (`4.89%` vs `5.01%`).
- **Pass 3 (`run_pass_3_causal`, lines 180-261):**
  - Isolates `operating_system == "iOS"` & `device == "mobile"`: `safari` `20/134` (`14.93%`) vs `chrome` `6/140` (`4.29%`), Fisher `OR = 3.918`, `p = 0.00335`, `3.48x` relative risk, E-value `6.42` (overall Safari E-value `5.84`).
  - Isolates `desktop + chrome`: `Windows` `1.64%` (`4/244`) vs `macOS` `6.40%` (`16/250`) and `Linux` `5.56%` (`15/270`).
  - Generates `full_segment_table` with Wilson 95% CIs for every `operating_system x device x browser` cell.
- **Pass 4 (`run_pass_4_sre_latency`, lines 267-348):**
  - Splits latency by `["variant", "cta"]`: `control|add_to_cart` (`0.075s` median, `53` slow `> 0.5s`), `treatment|add_to_cart` (`0.077s` median, `101` slow `> 0.5s`), `treatment|buy_now` (`0.149s` median = `1.94x` slower, `0.266s` p95, `5` slow `> 0.5s`; `106` total slow in treatment vs `53` in control).
  - Runs `mannwhitneyu` on `buy_now` vs `treatment add_to_cart` latency and `chi2_contingency` on slow-spike counts.
  - Lists top slow dates (`top_slow_incident_days`) and full HTTP `status` breakdown (`error_taxonomy`).
- **Pass 5 (`run_pass_5_bayesian`, lines 354-439):**
  - Draws `100,000` samples from `Beta(1 + k, 1 + n - k)` for Mobile Safari and Other visitors: `P(Safari > Other) = 0.99999`, `95%` credible lift `[5.16, 17.25]` pp.
  - Applies Empirical Bayes shrinkage (`prior_strength = 40.0` centered at global `5.0%` rate) so tiny cells (`desktop | safari`, `n=5`, raw `0%`) pull cleanly toward `~4.4%` instead of reporting extreme noise.

---

### 5.3 `src/shopsphere_ab/passes_advanced.py` (Passes 6 to 9)

- **Pass 6 (`run_pass_6_ml_and_leakage`, lines 27-231):**
  - Runs 5-fold `StratifiedKFold` `cross_val_predict` on pre-click features (`device`, `browser`, `operating_system`, `protocol`, `ist_hour`, `ist_dayofweek`, `is_ipv6`).
  - Benchmarks `LogisticRegression` (Mobile Safari only vs L2 rich pre-click), `XGBClassifier`, and `MLPClassifier`.
  - Runs `LinearRegression` (OLS) to prove it emits invalid negative probability predictions (`< 0`).
  - Runs `leaked_xgb` adding `request_time`, `bytes`, `status` to demonstrate `> 0.84` AUC (`0.8592` in `ten_pass_results.json`) from target leakage.
  - Fits `LogisticRegression(C=0.5)` on pre-click data and exports `odds_ratio = exp(coef)` (`top_positive_odds_ratios` and `top_negative_odds_ratios`).
- **Pass 7 (`run_pass_7_resampling_and_power`, lines 237-341):**
  - 10,000-iteration bootstrap CI for pp diff and relative rate.
  - 10,000-iteration exact `hypergeometric` permutation test.
  - 31-day cumulative Fisher p-value trace (`daily_trajectory`).
  - Sample-size power grid (`next_experiment_power_grid`) for baseline conversion `[5%, 8%, 12%]` and relative lifts `[5%, 10%, 15%]`.
- **Pass 8 (`run_pass_8_ux_and_denominator_bounds`, lines 347-389):**
  - Builds a `5 x 5` matrix of Control vs Treatment page views (`25k, 40k, 50k, 60k, 80k`) showing implied true click-through lift (`-11.6 pp` to `+11.6 pp`) given `4,200` clickers per arm.
- **Pass 9 (`run_pass_9_adversarial_cfo`, lines 395-502):**
  - Captures executive recommendation (hold global rollout, fix `buy_now` latency, add exposure logging), 3 quantitative Go/No-Go gates, evidence ledger, and `rubric_8_questions_human_answers`.

---

### 5.4 `src/shopsphere_ab/pipeline.py` (Pass 10 Orchestrator)

`run_all_passes()` (lines 30-71) loads datasets via `load_experiment_datasets()`, runs `run_pass_1_baseline` through `run_pass_9_adversarial_cfo`, packs them into `master_results`, and writes `outputs/ten_pass_results.json`.

---

### 5.5 `src/shopsphere_ab/train_gpu_suite.py` (RTX 5070 Models, Backprop, Bandits)

1. **`extract_browser_major` & `extract_ip_prefix` (lines 44-58):** Extracts major browser version (`151.0`, `152.0`, etc.) and IP subnet prefix (first 2 octets for IPv4 or first 2 hex groups for IPv6).
2. **`build_rich_features` (lines 61-90):** Creates `CAT_COLS` (`8` categorical columns) and `NUM_COLS` (`11` numeric columns, including cyclical `hour_sin`/`hour_cos`/`dow_sin`/`dow_cos` so `23:00` sits next to `00:00`). Zero post-click columns are included.
3. **`TabularResNet` (lines 118-143):** Neural net with `Linear(D -> 64) -> BatchNorm1d -> SiLU -> Dropout(0.30)`, one 2-layer residual block (`hidden + res_block(hidden)`), and `Linear(64 -> 1)`.
4. **`train_pytorch_cv` (lines 146-237):** Runs PyTorch on `DEVICE` (`cuda` on RTX 5070) across 5 CV folds. Inside every mini-batch: `zero_grad()` -> forward pass -> `BCEWithLogitsLoss` (Track 1) or `SmoothL1Loss` (Track 3) -> `loss.backward()` -> measures total parameter gradient L2 norm -> clips gradients at `1.0` -> `AdamW` step -> `CosineAnnealingLR` decay -> saves predictions from best `val_loss` epoch. Returns `(oof_preds, backprop_history)`.
5. **`run_track_1_classifier_hill_climb` (lines 240-401):**
   - `iter_0_basic_logreg`: `0.5128` ROC-AUC (`0.19693` LogLoss)
   - `iter_1_rich_logreg_tuned` (`best C=0.05`): **`0.5551` ROC-AUC** (`0.19713` LogLoss)
   - `iter_2_xgb_cuda_tuned` (`depth=2, reg_lambda=10.0`): `0.5197` ROC-AUC (`0.19960` LogLoss)
   - `iter_3_catboost_native_cat` (`depth=4`): `0.5334` ROC-AUC (`0.19742` LogLoss)
   - `iter_4_lightgbm_regularized` (`min_child_samples=40`): `0.5544` ROC-AUC (`0.19791` LogLoss)
   - `iter_5_pytorch_cuda_resnet` (40 epochs on CUDA): `0.5490` ROC-AUC (`0.20251` LogLoss)
   - `iter_6_ensemble_blend` (`0.594 * LogReg + 0.406 * CatBoost`): `0.5525` ROC-AUC (**best `0.19674` LogLoss**)
6. **`run_track_2_contextual_bandit` (lines 404-573):**
   - Simulates chronological arrival across `4,200` treatment visitors with `reward = buy_now - 0.65 * max(0, request_time - 0.10)`.
   - Runs **Thompson Sampling** (tracks `[count, sum_reward]` per `os_x_browser`, samples `Normal(mean, 0.35 / sqrt(count))`), **LinUCB** (online ridge regression `A_inv @ b_vec` + confidence bonus `0.25 * sqrt(x^T A^-1 x)`), and **PyTorch Neural Bandit** (`d -> 32 -> 16 -> 1` MLP with epsilon-greedy exploration and `412` replay backprop updates).
   - Net utilities at `lambda = 0.65`: Static 100% (`74.98`), LinUCB (`63.32`), Thompson Sampling (`40.90`), PyTorch Neural Bandit (`29.92`).
7. **`run_track_3_latency_predictor` (lines 576-693):**
   - Predicts `log1p(request_time)` across `10,000` requests using `build_rich_features` + `variant`, `cta`, `status_code`:
     - `CatBoost Regressor`: **`45.78 ms` MAE**, `0.5856` `R^2(log)`
     - `PyTorch TabularResNet (cuda)`: `45.81 ms` MAE, `0.5737` `R^2(log)`
     - `XGBoost Regressor (cuda)`: `46.46 ms` MAE, `0.5777` `R^2(log)`
     - `Ridge Regression`: `47.23 ms` MAE, `0.5719` `R^2(log)`
   - Predicts slow spikes (`request_time > 0.5s`, `159` positives): `LogisticRegression` **`0.9199` ROC-AUC**, `XGBoost (cuda)` `0.9168` ROC-AUC.

---

### 5.6 `src/shopsphere_ab/grokking_and_bandit_sweep.py`

1. **`run_grokking_stress_test` (lines 32-136):** Full-batch `TabularResNet(hidden_dim=128, dropout=0.10)` for `1,200` epochs on an 80/20 split (`3,360` train / `840` val) on the RTX 5070:
   - `wd_0.01_standard`: `final_train_auc = 0.9994`, `final_val_auc = 0.5148` (best `0.5656`)
   - `wd_0.15_heavy_grokking`: `final_train_auc = 0.9993`, `final_val_auc = 0.4805` (best `0.5659`)
   - Validation segment oracle ceiling: `0.5429`.
   Proves grokking fails on noisy human click data.
2. **`run_bandit_cost_frontier` (lines 139-219):** Sweeps `lambda` across `[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]` (saved in `outputs/grokking_and_bandit_results.json`). Crossover happens at `lambda = 0.5` (`LinUCB = 106.67` vs `Static 100% = 106.14`), and at `lambda = 1.0` Thompson Sampling (`12.14`) beats Static 100% (`2.27`) by `5.3x`.

---

### 5.7 `src/shopsphere_ab/charts.py` (All 6 PNG Charts)

- `plot_chart_1_causal_and_shrinkage` -> `outputs/charts/01_causal_within_ios_and_eb_shrinkage.png` (iOS Safari vs Chrome forest plot + Empirical Bayes shrinkage)
- `plot_chart_2_sre_latency` -> `outputs/charts/02_sre_endpoint_latency_forensics.png` (Buy Now `149ms` vs `77ms` median + daily `>500ms` spikes)
- `plot_chart_3_bayesian_and_peeking` -> `outputs/charts/03_bayesian_posterior_and_sequential_peeking.png` (Beta-Binomial posteriors + 31-day p-value curve)
- `plot_chart_4_ml_leakage_and_denominator` -> `outputs/charts/04_ml_benchmark_leakage_and_denominator_bounds.png` (Pre-click vs leaked ML bars + `5x5` missing page-view heatmap)
- `plot_chart_5_gpu_training` -> `outputs/charts/05_gpu_training_results.png` (4-panel: Hill-Climb, PyTorch Loss + Grad L2 Norm, Bandit Curves, Latency MAE)
- `plot_chart_6_grokking_and_frontier` -> `outputs/charts/06_grokking_and_bandit_frontier.png` (1,200-epoch Grokking memorization + Bandit `lambda` frontier)

---

### 5.8 `outputs/dashboard.html` (HTML, CSS, and JavaScript Simulators)

`outputs/dashboard.html` is a single self-contained file (`242` lines) requiring zero servers or build tools:

- **CSS (lines 7-84):** Uses CSS variables (`--bg: #0b0d12`, `--card: #131722`, `--emerald: #10b981`, `--rose: #f43f5e`, `--sky: #38bdf8`, `--amber: #f59e0b`) and responsive CSS Grid (`grid-template-columns: repeat(auto-fit, ...)`).
- **HTML Structure (lines 86-180):**
  1. `kpi-grid` (lines 92-113): 4 headline cards (`14.93% vs 4.29%`, `1.94x Slower`, `0.5551 AUC`, `0.999 -> 0.481`).
  2. `sim-grid` (lines 115-153): Two interactive cards with `<input type="range">` sliders (`lam-slider`, `ctrl-views`, `treat-views`).
  3. `gallery` (lines 155-180): Embeds all 6 PNG charts via relative paths (`charts/01_...png` to `charts/06_...png`).
- **JavaScript Logic (lines 182-240):**
  - **`frontier` lookup table (lines 183-191):** Stores exact precomputed net utility values from `grokking_and_bandit_results.json` for `lambda` in `0.0` to `3.0`.
  - **`segments` array (lines 192-199):** Holds each segment's Buy Now rate and `extraLat: 0.049` (which comes directly from Buy Now's median `0.149s` minus the `0.100s` latency threshold = `0.049s` excess delay per Buy Now action).
  - **`updateBandit()` (lines 201-218):** Reads `lam-slider`, displays Static/TS/LinUCB utilities, loops over `segments`, computes `net = s.rate - lam * s.extraLat`, and dynamically draws `<span class="pill pill-on">SHOW BUY NOW</span>` if `net > 0` else red `HIDE BUY NOW`.
  - **`updateCTR()` (lines 220-233):** Reads `ctrl-views` (`c`) and `treat-views` (`t`), computes `cCtr = (4200 / c) * 100` and `tCtr = (4200 / t) * 100`, displays `diff = tCtr - cCtr` in green if `>= 0` or red if `< 0`.
  - **Lines 235-239:** Attaches `"input"` listeners to all 3 sliders and calls `updateBandit()` + `updateCTR()` once on page load.

---

### 5.9 Notebooks and Builders (`scripts/` and `notebooks/`)

1. **`scripts/build_simple_notebook.py` -> `notebooks/shopsphere_simple_submission.ipynb` (Recommended for submission & live demo):**
   - **Cell 1:** Regex `PATTERN` + `parse_os` + `load_log` + auto-detects `../data/*.log` or opens Colab `files.upload()` + deduplicates to 1st click (`4,200` per arm, `0` crossover).
   - **Cell 2:** Prints summary table (`14.93%` vs `4.67%`), Fisher test (`OR = 3.579, p = 7.89e-6`), and draws zero-based bar chart (`ylim(0, 18)`).
   - **Cell 3:** Same-phone iPhone check (`14.93%` vs `4.29%`, `p = 0.0033`) + server latency by button (`0.149s` vs `0.077s`, `106` vs `53` slow).
   - **Cell 4:** 5-fold CV `LogisticRegression` (`0.5718` AUC) vs `XGBClassifier` (`0.5647` AUC) + 2-line target leakage demo (`XGBoost + request_time = 0.8436` AUC).
   - **Cell 5:** 15-line Thompson Sampling loop at `lambda = 1.0` (`12.14` vs `2.27` Static 100%).
   - **Cell 6:** All 8 assignment questions answered in plain English.
2. **`scripts/build_colab_notebook.py` -> `notebooks/shopsphere_10_pass_master_analysis.ipynb`:**
   Full 10-pass standalone Colab version adding Pass 2 repeat-click audit, Pass 5 Bayesian Monte Carlo (`100,000` Beta draws), Pass 6 `MLPClassifier` + `LinearRegression` negative-probability check, and Pass 7/8 bootstrap + missing-denominator table.

---

### 5.10 Automated Tests (`tests/test_ten_pass_forensics.py`)

Contains 4 `pytest` functions:
1. `test_log_integrity_and_pass_1_baseline`: Asserts `0` unparsed lines, `5,000` clicks per arm, `4,200` visitors per arm, `0` crossover, `5.0%` overall, `14.93%` vs `4.67%`, Fisher `OR ~ 3.579`, `p < 1e-5`.
2. `test_forensic_causal_sre_bayesian_and_ml_invariants`: Asserts `736` repeat visitors with `0` CTA switches, `14.93%` vs `4.29%` within-iOS (`p < 0.005`), `1.8x+` latency ratio, `106` vs `53` slow requests, Bayesian `P > 0.999`, pre-click LogReg beats XGBoost and MLP, leaked XGBoost `> 0.84`, and OLS emits negative probabilities.
3. `test_gpu_training_results_artifacts`: Asserts `outputs/gpu_training_results.json` ran on `cuda` (`RTX 5070`), all 7 hill-climb AUCs `< 0.75` (no leakage), `40` PyTorch backprop epochs with decreasing `train_loss` and positive `grad_l2_norm`, `5` bandit policies, `4` regression models, and `2` slow-spike classifiers.
4. `test_grokking_frontier_dashboard_and_linkedin_artifacts`: Asserts `grokking_and_bandit_results.json` (`120` logged grokking checkpoints, `7` frontier lambdas), `outputs/dashboard.html`, `LINKEDIN_POST.md`, and `docs/FIRST_PRINCIPLES_GUIDE.md` exist and contain zero Unicode em (`\u2014`) or en (`\u2013`) dashes.

---

## 6. Step-by-Step Setup and Run Guide (Windows, Linux, Google Colab)

### Option A: Windows PowerShell (Your Local Workstation)
```powershell
cd E:\shopsphere-ab-forensics
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"

# 1. Run Passes 1-9 and write outputs/ten_pass_results.json
E:\Python312\python.exe -m shopsphere_ab.pipeline

# 2. Generate Charts 1-4 (or call plot_chart_5_gpu_training / plot_chart_6_grokking_and_frontier)
E:\Python312\python.exe -m shopsphere_ab.charts

# 3. Rebuild both notebooks if needed
E:\Python312\python.exe scripts\build_simple_notebook.py
E:\Python312\python.exe scripts\build_colab_notebook.py

# 4. Run all 4 pytest verification checks
E:\Python312\python.exe -m pytest tests/ -v

# 5. Open the interactive dashboard in your browser
Start-Process outputs\dashboard.html
```

### Option B: Linux / macOS Terminal
Make sure `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `xgboost`, `nbformat`, and `pytest` are installed in your active Python environment, then run:
```bash
cd /mnt/e/shopsphere-ab-forensics
export PYTHONPATH=src
python3 -m shopsphere_ab.pipeline
python3 -m shopsphere_ab.charts
python3 -m pytest tests/ -v
```

### Option C: Google Colab (Zero Local Setup)
1. Go to `https://colab.research.google.com` -> **File -> Upload notebook**.
2. Upload `notebooks/shopsphere_simple_submission.ipynb` (or `notebooks/shopsphere_10_pass_master_analysis.ipynb`).
3. Click **Runtime -> Run all**.
4. When Cell 1 prompts `Choose Files`, select both `data/control_add_to_cart_access.log` and `data/treatment_add_to_cart_buy_now_access.log`.

### Option D: Re-Running GPU Training on ChaosForce (`friend-1-windows` RTX 5070)
```powershell
ssh redan@chaosforce.tail043032.ts.net "git -C C:\Users\redan\repos\shopsphere-ab-forensics pull --ff-only && set PYTHONPATH=C:\Users\redan\repos\shopsphere-ab-forensics\src&& set OMP_NUM_THREADS=4&& C:\Users\redan\AppData\Local\Programs\Python\Python314\python.exe -u -m shopsphere_ab.train_gpu_suite"
```

---

## 7. Cookbook: How to Edit Code and Add New Features Yourself

### Recipe 1: Extract a New Column from the Raw Logs (Example: `is_http3`)
1. Open `src/shopsphere_ab/parser.py`, go to line 119 inside `read_nginx_log`.
2. Add:
   ```python
   click_frame["is_http3"] = click_frame["protocol"] == "HTTP/3.0"
   ```
3. Every downstream file (`passes_core.py`, `passes_advanced.py`, `train_gpu_suite.py`) automatically gets `is_http3`.

### Recipe 2: Add a New Analytical Check ("Pass 11")
1. Open `src/shopsphere_ab/passes_advanced.py` and add at the bottom:
   ```python
   def run_pass_11_http3_check(datasets: ExperimentDatasets) -> dict[str, Any]:
       tv = datasets.treatment_visitors
       summary = tv.groupby("protocol")["is_buy_now"].agg(["count", "sum", "mean"])
       return {"protocol_breakdown": summary.round(4).to_dict(orient="index")}
   ```
2. Open `src/shopsphere_ab/pipeline.py`, import `run_pass_11_http3_check`, call `pass_11 = run_pass_11_http3_check(datasets)` inside `run_all_passes()`, and add `"pass_11_http3": pass_11` to `master_results`.
3. Add an `assert` in `tests/test_ten_pass_forensics.py` and run `pytest tests/ -v`.

### Recipe 3: Add a New Pre-Click Feature to ML (Zero Leakage)
1. Open `src/shopsphere_ab/train_gpu_suite.py`, edit `build_rich_features()` (lines 61-90), e.g.:
   ```python
   feat["is_http3"] = (frame["protocol"] == "HTTP/3.0").astype(float)
   ```
2. Add `"is_http3"` to `NUM_COLS` (lines 103-115) if numeric, or `CAT_COLS` (lines 93-102) if text.
3. **Never** add `request_time`, `status`, `bytes`, or `request_id` to Track 1 (they happen *after* the click).

### Recipe 4: Change the Bandit Reward Formula
1. Open `src/shopsphere_ab/train_gpu_suite.py`, lines 410-413:
   ```python
   latency_penalty_weight = 0.65
   excess_latency = np.maximum(0.0, tv["request_time"].to_numpy() - 0.10)
   buy_now_flag = tv["is_buy_now"].astype(float).to_numpy()
   realized_reward_show = buy_now_flag - latency_penalty_weight * excess_latency
   ```
2. For example, to penalize HTTP `5xx` server errors too, subtract `0.5 * (tv["status"] >= 500).astype(float).to_numpy()`.

### Recipe 5: Add a New Segment to the Interactive Dashboard (`outputs/dashboard.html`)
1. Open `outputs/dashboard.html` around lines 192-199 inside `const segments = [...]`.
2. Add a new object, e.g. `{ name: "Android | opera (n=164)", rate: 0.0427, extraLat: 0.049 },`.
3. Save and refresh the browser tab; `updateBandit()` immediately updates the live table.

### Recipe 6: Add a New Chart to `charts.py`
1. Copy the structure of `plot_chart_6_grokking_and_frontier` in `src/shopsphere_ab/charts.py` (use `_style_axis(ax)` and `BG_COLOR`).
2. Save to `output_dir / "07_my_new_chart.png"`.

### Recipe 7: Rebuild and Smoke-Test Notebooks After Editing Builders
```bash
python scripts/build_simple_notebook.py
cd notebooks
python -c "import matplotlib; matplotlib.use('Agg'); import nbformat; nb=nbformat.read('shopsphere_simple_submission.ipynb', as_version=4); ns={}; [exec(c.source, ns) for c in nb.cells if c.cell_type=='code']"
```

---

## 8. Professor Q&A Bank (All 8 Rubric Questions + 10 Tough Follow-Ups)

### The 8 Official Rubric Questions (Page 11 of Assignment Guide)
1. **What does one row represent?** One HTTP `POST` click request sent when someone clicked Add to Cart or Buy Now, not a unique person and not a page view.
2. **Why 5,000 clicks but 4,200 visitors?** `736` treatment visitors clicked 2 to 4 times, creating `800` repeat clicks (`5,000` total lines from `4,200` unique visitors).
3. **Why keep only the first CTA click?** Randomization happened per visitor, not per click. Keeping only the first chronological click gives 1 row per person so repeat clickers do not break independence in Fisher's exact test.
4. **What percentage of treatment visitors selected Buy Now?** `210 / 4,200` = **`5.00%`**.
5. **Mobile Safari vs other visitors:** **`14.93%`** (`20 / 134`) vs **`4.67%`** (`190 / 4,066`), a **`+10.25` pp** gap (`10.26` from rounded values) and **`3.19x`** relative rate. Still, `85.07%` of Mobile Safari users chose Add to Cart.
6. **What does `p < 0.05` suggest?** Fisher `p = 7.89e-6` means seeing a gap this extreme by sampling luck alone under a zero-difference null happens fewer than 8 times in a million. It does not measure business profit or prove causation.
7. **Why does this not prove Safari caused it?** Visitors were randomly split between Control and Treatment pages, **not** randomly assigned to browsers. Even holding Apple hardware constant, self-selected Safari users can differ in Apple Pay setup or saved cards.
8. **Extra data needed to measure product-page conversion?** Total **page-view (exposure) logs** including visitors who never clicked, plus **completed purchase / revenue records** joined by `visitor_id`.

### 10 Tough Follow-Up Questions (With Exact Answers)
1. **"Why did you say Safari isn't just rich iPhone owners?"** -> Because the logs contain both Safari and Chrome on iPhones (`passes_core.py:185-199`). On iPhones alone, Safari is `14.93%` (`20/134`) vs Chrome `4.29%` (`6/140`), a `3.48x` gap (`p = 0.00335`).
2. **"How did you catch the server slowdown if overall medians looked fine?"** -> Variant-level medians (`75ms` vs `80ms`) hide Buy Now because Buy Now is only 5% of clicks. Grouping by `["variant", "cta"]` (`passes_core.py:272-284`) exposes `/api/v1/checkout/buy-now` at `149ms` median (`1.94x` slower) and `106` vs `53` slow requests (`> 500ms`).
3. **"Did repeat clickers ever change their mind?"** -> No. `0` out of `736` repeat treatment visitors switched buttons (`passes_core.py:136`). Keeping `keep="last"` gives the exact same `14.93%` vs `4.67%` result.
4. **"Why use Wilson CIs instead of normal `p +/- 1.96*SE`?"** -> Small segments like `desktop | safari` (`0/5`) break normal intervals (`0 +/- 0`), whereas Wilson CIs (`passes_core.py:15-32`) stay realistic and bounded inside `[0, 1]`.
5. **"Why did simple Logistic Regression beat XGBoost and your PyTorch ResNet?"** -> Only `210` positives across `4,200` rows. The true signal is simple and additive (`iOS Safari` up, `Windows Chrome` down), so complex models fit noise (`0.5551` LogReg vs `0.5197` XGBoost vs `0.5490` ResNet).
6. **"Why didn't you use OLS Linear Regression?"** -> Binary target at `5%` base rate causes OLS to predict impossible negative probabilities (`passes_advanced.py:134-141`).
7. **"How could someone fake 0.85 AUC on this dataset?"** -> By leaking `request_time` into `X`. Since Buy Now is `1.94x` slower, trees peek at the server response time (`0.8592` AUC in Pass 6, `0.8436` in the simple notebook).
8. **"What is grokking and why did you test 1,200 epochs?"** -> Grokking is delayed generalization after memorizing training data under heavy weight decay (`0.15`). On our RTX 5070 (`grokking_and_bandit_sweep.py`), train AUC hit `0.9993` while validation AUC stayed at `0.4805`, proving noisy human clicks have no hidden deterministic formula to grok.
9. **"When do bandits actually beat showing Buy Now to everyone?"** -> Once slow checkouts carry latency cost `lambda >= 0.5` (`grokking_and_bandit_sweep.py:196`). At `lambda = 1.0`, Thompson Sampling (`12.14`) beats Static 100% (`2.27`) by `5.3x` by hiding Buy Now on low-uptake segments (`Windows | chrome`, `1.64%`).
10. **"Should ShopSphere ship Buy Now globally?"** -> No. Fix `/api/v1/checkout/buy-now` latency first, log page-view impressions, then run an exposure-tracked A/B test.

---

## 9. Live Hackathon Demo Playbook and Common Mistakes

### 30-Second Pre-Flight Setup
Have 3 windows open:
1. `outputs/dashboard.html` in Chrome/Edge.
2. `notebooks/shopsphere_simple_submission.ipynb` in VS Code / Jupyter / Colab.
3. Terminal at repo root with `PYTHONPATH` set (`$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"` on PowerShell, or `export PYTHONPATH=src` on Linux/macOS).

### 5-Minute Live Demo Script
- **0:00-0:45 (Raw Data):** Run `Get-Content data\control_add_to_cart_access.log -TotalCount 2` and `Get-Content data\treatment_add_to_cart_buy_now_access.log -TotalCount 2` (`head -n 2` on Linux). Point out missing `cta=` in Control, `rt=`, `visitor_id=`, and `user_agent`.
- **0:45-1:45 (Pipeline + Pytest):** Run `python -m shopsphere_ab.pipeline` and `pytest tests/ -v`. Point out `0` unparsed lines, `0` crossover, `14.93%` vs `4.29%` iOS split, `1.94x` latency ratio, and `4 passed`.
- **1:45-3:00 (6-Cell Notebook):** Click **Run All** on `shopsphere_simple_submission.ipynb` and show the zero-based bar chart (Cell 2), iPhone + latency table (Cell 3), honest vs leaked AUC (Cell 4), and 15-line Thompson Sampling (Cell 5).
- **3:00-4:15 (Live Sliders):** Switch to `outputs/dashboard.html`. Drag `lambda` from `0.0` -> `1.0` -> `1.5` to flip `Windows | chrome` to red `HIDE BUY NOW`. Drag Control/Treatment Page Views sliders to `40k` vs `50k` to show `-2.10 pp` implied lift.
- **4:15-5:00 (Decision):** State the 3-step rollout plan (fix Buy Now latency -> log page views -> re-test).

### 5 On-the-Spot Challenge Tweaks
1. **Keep LAST click instead of FIRST click:** Change `keep='first'` to `keep='last'` in Cell 1 -> rates stay `14.93%` vs `4.67%` because `0/736` repeat visitors switched CTA.
2. **Full OS x Browser breakdown:** Run `print(tv.groupby(["os", "device", "browser"])["buy_now"].agg(["count", "sum", lambda s: round(s.mean()*100, 2)]))` -> highlights `Windows desktop chrome` (`1.64%`).
3. **HTTP Error Rate (`4xx`/`5xx`) by button:** Run `print(pd.crosstab([clicks["variant"], clicks["cta"]], clicks["status"]))` -> shows `243/250` (`97.2%`) `201` on `buy_now` vs `4,563/4,750` (`96.06%`) on treatment `add_to_cart` (speed is the issue, not crashes).
4. **Live 10,000-Hat Simulation:**
   ```python
   rng = np.random.default_rng(42)
   hat = np.array([1] * 210 + [0] * 3990)
   hits = sum(rng.choice(hat, size=134, replace=False).sum() >= 20 for _ in range(10_000))
   print(f"Lucky 20+ out of 10,000 draws: {hits}")
   ```
5. **Print Top Logistic Regression Odds Multipliers:**
   ```powershell
   E:\Python312\python.exe -c "import json; r=json.load(open('outputs/ten_pass_results.json')); print('TOP +:', r['pass_6_ml_leakage']['top_positive_odds_ratios'][:3]); print('TOP -:', r['pass_6_ml_leakage']['top_negative_odds_ratios'][-3:])"
   ```

### 6 Common Mistakes to Avoid
1. Forgetting `sort_values("timestamp")` before `drop_duplicates(..., keep="first")`.
2. Fitting `OneHotEncoder` or `StandardScaler` outside CV folds (leaks validation statistics).
3. Putting `request_time`, `status`, or `bytes` into Track 1 (`0.85+` fake AUC).
4. Using accuracy on a 5% positive class (`95%` accuracy from predicting all zeros).
5. Trusting raw `0%` or `33%` rates on 3-to-5-person cells instead of Wilson CIs / Empirical Bayes.
6. Forgetting `PYTHONPATH=src` when running `python -m shopsphere_ab.*`.
