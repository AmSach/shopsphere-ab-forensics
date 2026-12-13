# ShopSphere A/B Test: Complete First-Principles Engineering Guide

This guide explains **everything** in this repository from zero. You do not need to know statistics, machine learning, or software architecture beforehand. By the end, you will understand what the data is, why every file exists, how every line of Python connects, and how to add your own features or change the models without breaking anything.

---

## Table of Contents

1. [What This Project Actually Is (Plain English)](#1-what-this-project-actually-is-plain-english)
2. [The 7 First-Principles Ideas Behind Everything We Built](#2-the-7-first-principles-ideas-behind-everything-we-built)
3. [Project Map: Folders, Layers, and Data Tables](#3-project-map-folders-layers-and-data-tables)
4. [File-by-File Code Walkthrough](#4-file-by-file-code-walkthrough)
   - [4.1 `parser.py`: Turning Raw Text Into Clean Tables](#41-parserpy-turning-raw-text-into-clean-tables)
   - [4.2 `passes_core.py`: Passes 1 to 5 (Baseline, Repeats, iPhone Split, Server Speed, Bayesian)](#42-passes_corepy-passes-1-to-5-baseline-repeats-iphone-split-server-speed-bayesian)
   - [4.3 `passes_advanced.py`: Passes 6 to 9 (ML Check, Resampling, Missing Views, 8 Answers)](#43-passes_advancedpy-passes-6-to-9-ml-check-resampling-missing-views-8-answers)
   - [4.4 `pipeline.py`: Running All Passes and Saving JSON](#44-pipelinepy-running-all-passes-and-saving-json)
   - [4.5 `train_gpu_suite.py`: GPU Models, Backpropagation, and Live Bandits](#45-train_gpu_suitepy-gpu-models-backpropagation-and-live-bandits)
   - [4.6 `grokking_and_bandit_sweep.py`: The 1,200-Epoch Test and Latency-Cost Sweep](#46-grokking_and_bandit_sweeppy-the-1200-epoch-test-and-latency-cost-sweep)
   - [4.7 `charts.py`, `dashboard.html`, Notebooks, and Tests](#47-chartspy-dashboardhtml-notebooks-and-tests)
5. [Cookbook: How to Change Code and Add Your Own Features](#5-cookbook-how-to-change-code-and-add-your-own-features)
6. [Common Mistakes and How to Avoid Them](#6-common-mistakes-and-how-to-avoid-them)
7. [Live Hackathon Demo Playbook (Show, Run, and Edit on the Spot)](#7-live-hackathon-demo-playbook-show-run-and-edit-on-the-spot)

---

## 1. What This Project Actually Is (Plain English)

Imagine an online store called **ShopSphere** selling a kettle (`BC-K100`, BrewCraft Precision Pour-Over Kettle, Rs 4,499). They ran an A/B test on the product page:

- **Control page (old page):** Shows one yellow button: **Add to Cart**.
- **Treatment page (new page):** Shows two stacked buttons: **Add to Cart** plus a new orange button: **Buy Now**.

When someone clicks a button on a website, their browser sends a request to the web server (Nginx). The server writes **one text line** into a log file for every click. We were given two files in `data/`:

- `data/control_add_to_cart_access.log` (5,000 text lines)
- `data/treatment_add_to_cart_buy_now_access.log` (5,000 text lines)

Here is what one real line in the treatment log looks like:

```text
198.51.100.248 - - [01/Aug/2026:02:40:04 +0530] "POST /api/v1/checkout/buy-now/BC-K100 HTTP/2.0" 201 240 "https://www.shopsphere.example/product/brewcraft-precision-pour-over-kettle/BC-K100" "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36" rt=0.179 request_id=729b6035b12720e88817f5ba visitor_id=v_0f790aa0bcd7ec01 experiment=cart_button_v1 variant=treatment device=desktop browser=chrome cta=buy_now
```

Notice two critical facts right away:
1. Each line is **one button click**, not one person and not one page view.
2. People who looked at the kettle page and left **without clicking anything** are **not in these files**.

Our job is to answer three questions honestly:
1. On the new page, did **Mobile Safari** users pick **Buy Now** more often than everyone else, and why?
2. Did adding **Buy Now** slow down or break the server?
3. What can we **not** claim from click-only logs?

---

## 2. The 7 First-Principles Ideas Behind Everything We Built

Forget textbook labels for a second. Every piece of math and code in this repository comes from 7 common-sense moves:

### Idea 1: Count people, not button mashes
Both files have `5,000` lines, yet only `4,200` unique `visitor_id` values. Why? Because `736` visitors on the treatment page clicked 2, 3, or 4 times (for example, `674` clicked twice, `60` clicked three times, `2` clicked four times). If one person clicks 4 times, they are still 1 person, not 4 people. So we sort every person's clicks from oldest to newest and keep only their **first click**.

### Idea 2: The "slips of paper in a hat" luck check
On the treatment page (`4,200` visitors):
- `210` clicked **Buy Now** (`5.00%`).
- `3,990` clicked **Add to Cart** (`95.00%`).

Inside that group, Mobile Safari users clicked Buy Now `20` out of `134` times (`14.93%`), while everyone else clicked it `190` out of `4,066` times (`4.67%`).

How do you check if `20 out of 134` could happen by pure luck? Put `4,200` paper slips in a hat: `210` say "Buy Now" and `3,990` say "Add to Cart." Shake the hat, pull `134` slips blindfolded, and count how many say "Buy Now." Repeat that thousands of times. Under pure luck, pulling `20` or more happens less than `8` times in a million (`p = 7.89e-6`). That is all Fisher's exact test and permutation testing are doing.

### Idea 3: Test your own excuse on the exact same phone
Whenever Safari scores high on an e-commerce site, people say: "Safari just means rich iPhone users."

Instead of guessing, look inside the `user_agent` text of the logs. Some iPhone owners used Safari, and some iPhone owners used Chrome:
- **iPhone + Safari:** `20` Buy Now out of `134` = **`14.93%`**
- **iPhone + Chrome:** `6` Buy Now out of `140` = **`4.29%`**

Same Apple hardware, **3.48x gap** (`p = 0.0033`). That kills the "it is just iPhone ownership" excuse. It points to browser-specific causes (like Safari Apple Pay / AutoFill or how Safari's bottom bar places the button near the thumb).

### Idea 4: Check the stopwatch for each button separately
Every line records `rt=...` (server response time in seconds). If you average the whole treatment log, it looks fast (`0.080s` median vs `0.075s` in control) because `95%` of treatment clicks are still Add to Cart.

When you split by which button was clicked:
- **Treatment Add to Cart** (`/api/v1/cart/items/BC-K100`): `0.077s` median (`77 ms`), `0.190s` p95
- **Treatment Buy Now** (`/api/v1/checkout/buy-now/BC-K100`): `0.149s` median (`149 ms`), `0.266s` p95 (**1.94x slower**)
- **Slow spikes (`rt > 0.5s`):** `53` in control vs **`106` in treatment** (doubled).

### Idea 5: Build a point system on unseen people, and catch cheating
Suppose you want a computer program to guess *before a visitor clicks* whether they will pick Buy Now (`1`) or Add to Cart (`0`):
1. Give the computer **only pre-click clues** (`device`, `browser`, `os`, `protocol`, `hour`, etc.).
2. Hide 20% of visitors as a blind exam, train on the other 80%, and repeat 5 times (`5-fold cross-validation`).
3. Measure how well the guesses rank real Buy Now clickers (`ROC-AUC`, where `0.50` is a coin flip and `1.00` is a mind reader).

What happens? Every honest model tops out around `0.555` (`LogisticRegression` = `0.5551`, `LightGBM` = `0.5544`, `PyTorch ResNet` = `0.5490`), because even inside Mobile Safari, `85%` of users still pick Add to Cart.

Now watch the **cheating trap**: if you accidentally include `request_time` (`rt`) in the clues, XGBoost jumps to **`0.8592` AUC** (`0.8436` in the simpler 5-feature notebook). Why? Because the Buy Now server endpoint takes twice as long (`149ms` vs `77ms`), so XGBoost peeks at the stopwatch *after* the click happened. In production, you do not have the server's response time before the user clicks.

### Idea 6: A live scoreboard that turns Buy Now ON or OFF per group
Showing Buy Now has an upside (some users click Buy Now) and a downside (slow server responses over `100ms` frustrate people). If you weight each click as `+1.0` and subtract `lambda * max(0, rt - 0.10)` for slow loads, a live scoreboard (Thompson Sampling) tests each `os|browser` group as visitors arrive.
- When `lambda = 0.0` or `0.5`, showing Buy Now to everyone is still fine (`+210.0` and `+106.14`).
- When `lambda = 1.0`, showing Buy Now to low-uptake groups like `Windows|chrome` (`1.64%` Buy Now) loses points to server delay. Thompson Sampling turns Buy Now **OFF** for weak groups and keeps it **ON** for strong groups (`iOS|safari`), scoring **`12.14` vs `2.27`** (`5.3x` better than showing Buy Now to 100% of users).

### Idea 7: Refuse to lie about missing page views
Both logs stop at `4,200` clicking visitors. We have **zero** count of how many total people opened the kettle page.
- If `50,000` people viewed Control (`8.40%` click rate) and `50,000` viewed Treatment (`8.40%` click rate), true lift is `0.00 pp`.
- If `40,000` viewed Control (`10.50%`) and `50,000` viewed Treatment (`8.40%`), true lift is **`-2.10 pp` (worse!)**.

Without page-view (impression) counts and completed-order records, you cannot claim Buy Now increased total conversion or revenue.

---

## 3. Project Map: Folders, Layers, and Data Tables

```text
shopsphere-ab-forensics/
|-- data/                                   # Layer 0: Untouched raw Nginx text logs (5,000 lines each)
|   |-- control_add_to_cart_access.log
|   +-- treatment_add_to_cart_buy_now_access.log
|-- src/shopsphere_ab/
|   |-- __init__.py                         # Package exports
|   |-- parser.py                           # Layer 1: Reads raw logs -> builds 5 clean DataFrames
|   |-- passes_core.py                      # Layer 2A: Passes 1 to 5 (stats, iOS check, latency, Bayes)
|   |-- passes_advanced.py                  # Layer 2A: Passes 6 to 9 (ML/leakage, bootstrap, bounds, 8 answers)
|   |-- pipeline.py                         # Layer 3: Runs Passes 1-9 -> writes outputs/ten_pass_results.json
|   |-- train_gpu_suite.py                  # Layer 2B: GPU ML hill-climb, bandits, latency predictor
|   |-- grokking_and_bandit_sweep.py        # Layer 2B: 1,200-epoch grokking test + lambda frontier sweep
|   +-- charts.py                           # Layer 4: Reads JSON + DataFrames -> draws 6 PNG charts
|-- scripts/
|   |-- build_colab_notebook.py             # Generates the full 10-pass Colab notebook
|   +-- build_simple_notebook.py            # Generates the clean 6-cell submission notebook
|-- notebooks/
|   |-- shopsphere_10_pass_master_analysis.ipynb
|   +-- shopsphere_simple_submission.ipynb  # Recommended standalone notebook for class submission
|-- outputs/
|   |-- ten_pass_results.json               # Saved outputs of Passes 1-9
|   |-- gpu_training_results.json           # Saved outputs from ChaosForce RTX 5070 run
|   |-- grokking_and_bandit_results.json    # Saved 1,200-epoch + frontier sweep outputs
|   |-- dashboard.html                      # Interactive HTML dashboard (open in any browser)
|   +-- charts/01..06_*.png                 # All 6 generated figures
|-- tests/
|   +-- test_ten_pass_forensics.py          # Automated verification checks (pytest)
|-- docs/
|   +-- FIRST_PRINCIPLES_GUIDE.md           # This guide
|-- README.md
+-- LINKEDIN_POST.md
```

### Dependency Rule (Why Nothing Gets Tangled)
Code only imports **downward**:
- `parser.py` imports **nothing** from the rest of the repo.
- `passes_core.py`, `passes_advanced.py`, `train_gpu_suite.py` import only `parser.py` (`ExperimentDatasets`).
- `grokking_and_bandit_sweep.py` imports `parser.py` and reuses `build_rich_features`, `TabularResNet`, `CAT_COLS`, `NUM_COLS`, `DEVICE` from `train_gpu_suite.py` (never duplicating feature code).
- `pipeline.py` calls `parser.py` -> `passes_core.py` -> `passes_advanced.py`.
- `charts.py` reads the JSON files and `ExperimentDatasets` to draw images.

### The 5 Tables Inside `ExperimentDatasets` (Built by `parser.py`)

When `load_experiment_datasets()` runs, it returns an immutable `ExperimentDatasets` object (`src/shopsphere_ab/parser.py:29-37`) holding 5 pandas tables:

| Attribute | Rows | What Each Row Is | How It Is Created |
| :--- | :---: | :--- | :--- |
| `control_clicks` | `5,000` | 1 click on Control page | Parsed from `control_add_to_cart_access.log`; missing `cta` filled with `"add_to_cart"` |
| `treatment_clicks` | `5,000` | 1 click on Treatment page | Parsed from `treatment_add_to_cart_buy_now_access.log`; `cta` is `"add_to_cart"` (`4,750`) or `"buy_now"` (`250`) |
| `combined_clicks` | `10,000` | Both logs stacked together | `pd.concat([control_clicks, treatment_clicks])`; used for server latency and error counts |
| `visitor_first_clicks` | `8,400` | First chronological click per visitor (`4,200` ctrl + `4,200` treat) | Sorted by `timestamp` (mergesort), then `.drop_duplicates(subset=["variant", "visitor_id"], keep="first")` |
| `treatment_visitors` | `4,200` | First click of each unique Treatment visitor | Filtered `variant == "treatment"`, adds `visitor_group` (`"Mobile Safari"` vs `"Other visitors"`) |

---

## 4. File-by-File Code Walkthrough

### 4.1 `parser.py`: Turning Raw Text Into Clean Tables

Location: `src/shopsphere_ab/parser.py`

1. **`NGINX_LOG_PATTERN` (lines 15-25):**
   A compiled regular expression (`re.compile`) that matches one full log line from start (`^`) to end (`$`):
   - `(?P<name>...)` creates a **named group**. Calling `regex_match.groupdict()` turns the matched text line straight into a Python dictionary like `{"ip": "...", "status": "201", ...}`.
   - `\S+` grabs non-space text (`ip`, `method`, `path`, `request_time`, `request_id`, `visitor_id`, `experiment`, `variant`, `device`).
   - `\[(?P<time>[^\]]+)\]` matches `[` then everything that is not `]` then `]`.
   - `"(?P<referrer>[^"]*)"` matches quoted strings without spilling across quotes.
   - `(?: cta=(?P<cta>[a-z_]+))?$` is an **optional non-capturing outer group** (`?` at the end). Control log lines have no `cta=` tag, while treatment lines end with `cta=add_to_cart` or `cta=buy_now`. One pattern handles both files cleanly.

2. **`extract_operating_system(user_agent)` (lines 40-52) and `extract_device_model(user_agent)` (lines 55-71):**
   - Checks `user_agent` substrings (`"iPhone"`/`"iPad"` -> `"iOS"`, `"Android"` -> `"Android"`, `"Windows"` -> `"Windows"`, `"Macintosh"` -> `"macOS"`, `"Linux"` -> `"Linux"`).
   - Pulls iOS version (`iPhone_iOS_19_5`) or Android hardware code (`Android_SM-S938B`, `Android_V2407`, `Android_Pixel 9`).

3. **`read_nginx_log(log_path)` (lines 74-121):**
   - Loops through every line; counts any line failing `NGINX_LOG_PATTERN` in `unparsed_count` (both logs have `0` unparsed lines).
   - Converts `status` and `bytes` to `int`, `request_time` to `float`, and `time` to UTC `timestamp`.
   - Calls `.fillna("add_to_cart")` on `cta` (line 105) so control rows all get `"add_to_cart"`.
   - Converts UTC timestamps to `Asia/Kolkata` (`+0530`, matching the log timezone) to derive `ist_date`, `ist_hour`, `ist_dayofweek`.
   - Adds helper boolean columns: `is_ipv6`, `is_http_success` (`200 <= status <= 299`), `is_buy_now`, and `is_mobile_safari`.

4. **`load_experiment_datasets(...)` (lines 124-161):**
   - Calls `read_nginx_log` on both files.
   - Sorts `combined_clicks` by `timestamp` using `kind="mergesort"` (a stable sort) and deduplicates on `["variant", "visitor_id"]`, keeping `"first"`.
   - Slices `treatment_visitors` and adds `visitor_group` (`"Mobile Safari"` vs `"Other visitors"`).

---

### 4.2 `passes_core.py`: Passes 1 to 5 (Baseline, Repeats, iPhone Split, Server Speed, Bayesian)

Location: `src/shopsphere_ab/passes_core.py`

- **Pass 1 (`run_pass_1_baseline`, lines 45-112):**
  Replicates the assignment baseline: checks `5,000` rows per arm, `4,200` unique visitors per arm, `0` crossover (`len(control_visitor_ids & treatment_visitor_ids)`), `5.00%` overall Buy Now (`210/4,200`), `14.93%` Mobile Safari (`20/134`) vs `4.67%` Other (`190/4,066`), `+10.25` pp difference (`10.25` from unrounded subtraction, `10.26` from rounded subtraction), `3.19x` relative rate, Fisher `OR = 3.579`, `p = 7.89e-6`, plus variant-level guardrails (`96.30%` vs `96.12%` HTTP success, `0.075s` vs `0.080s` median).

- **Pass 2 (`run_pass_2_forensics`, lines 118-174):**
  Inspects the `736` repeat treatment visitors (`674` with 2 clicks, `60` with 3 clicks, `2` with 4 clicks; `3,464` clicked once). Counts how many switched CTA (`0` out of `736`), how many started with a non-201 error (`26`), median time between first and last click (`9.3` days), protocol split (`HTTP/1.1`, `HTTP/2.0`, `HTTP/3.0`), and IPv6 vs IPv4 Buy Now rate (`4.89%` vs `5.01%`).

- **Pass 3 (`run_pass_3_causal`, lines 180-261):**
  1. Isolates `operating_system == "iOS"` and `device == "mobile"`, compares `safari` (`20/134 = 14.93%`) vs `chrome` (`6/140 = 4.29%`) via `fisher_exact` (`OR = 3.918`, `p = 0.00335`, `3.48x` relative risk).
  2. Computes `compute_e_value` (`6.42` within iOS, `5.84` overall): how strong an unmeasured confounder would need to be to erase the gap.
  3. Checks `desktop + chrome` by OS (`Windows` `1.64%` vs `macOS` `6.40%` vs `Linux` `5.56%`).
  4. Computes `compute_wilson_interval` (`95%` confidence bounds that stay valid near `0%` and for small `n`) across every `operating_system x device x browser` segment.

- **Pass 4 (`run_pass_4_sre_latency`, lines 267-348):**
  Groups `request_time` by `["variant", "cta"]`:
  - `control | add_to_cart`: `0.075s` median, `0.172s` p95, `53` requests `> 0.5s`
  - `treatment | add_to_cart`: `0.077s` median, `0.190s` p95, `101` requests `> 0.5s`
  - `treatment | buy_now`: `0.149s` median (`1.94x` slower than treatment Add to Cart), `0.266s` p95, `5` requests `> 0.5s` (`106` total slow requests in treatment vs `53` in control).
  Runs `mannwhitneyu` (non-parametric rank test because latency is skewed) and builds `error_taxonomy` (`201`, `400`, `409`, `429`, `500`, `502`).

- **Pass 5 (`run_pass_5_bayesian`, lines 354-439):**
  1. Draws `100,000` random samples from `Beta(1 + successes, 1 + failures)` for Mobile Safari and Other visitors, giving `P(Safari > Other) = 0.99999` and `95%` credible lift `[5.16, 17.25]` pp.
  2. Applies **Empirical Bayes shrinkage** with prior strength `M = 40` centered at the global `5.0%` rate (`alpha_prior = 0.05 * 40 = 2.0`, `beta_prior = 38.0`). Why? If `desktop | safari` has `0` out of `5` clicks, reporting `"0.00%"` is noisy; adding `40` pseudo-visitors pulls tiny cells safely toward the `5%` average while barely moving `mobile | chrome` (`n = 2,961`).

---

### 4.3 `passes_advanced.py`: Passes 6 to 9 (ML Check, Resampling, Missing Views, 8 Answers)

Location: `src/shopsphere_ab/passes_advanced.py`

- **Pass 6 (`run_pass_6_ml_and_leakage`, lines 27-231):**
  Benchmarks 5-fold `StratifiedKFold` out-of-fold predictions (`cross_val_predict`) using pre-click columns (`device`, `browser`, `operating_system`, `protocol`, `ist_hour`, `ist_dayofweek`, `is_ipv6`):
  - Compares `LogisticRegression`, `XGBClassifier`, `MLPClassifier`, and `LinearRegression` (proving OLS produces invalid negative probabilities `< 0` on a 5% binary target).
  - Then deliberately leaks `request_time`, `bytes`, and `status` into `leaked_xgb` to show how easy it is to fake `> 0.84` AUC (`0.8592` in `ten_pass_results.json`) if you forget causal boundaries.
  - Fits `LogisticRegression(C=0.5)` on pre-click data and converts coefficients to `odds_ratio = exp(coef)` to rank drivers.

- **Pass 7 (`run_pass_7_resampling_and_power`, lines 237-341):**
  Runs 10,000-iteration vectorized bootstrap (`rng.binomial`), 10,000-iteration exact hypergeometric permutation test (`rng.hypergeometric`), a 31-day cumulative Fisher p-value trajectory (showing why peeking early is misleading), and a sample-size grid (`next_experiment_power_grid`) for the real page-view test.

- **Pass 8 (`run_pass_8_ux_and_denominator_bounds`, lines 347-389):**
  Computes a `5 x 5` sensitivity table across hypothetical Control and Treatment page-view counts (`25k` to `80k`), proving `4,200` clickers per arm can correspond to anything from `-11.6 pp` to `+11.6 pp` true CTR lift.

- **Pass 9 (`run_pass_9_adversarial_cfo`, lines 395-502):**
  Stores the executive recommendation ("do not ship globally yet; fix Buy Now speed and log page views"), three Go/No-Go telemetry gates, evidence ledger, and plain-English answers to all 8 rubric questions (`rubric_8_questions_human_answers`).

---

### 4.4 `pipeline.py`: Running All Passes and Saving JSON

Location: `src/shopsphere_ab/pipeline.py`

`run_all_passes()` (lines 30-71) simply calls `load_experiment_datasets()`, runs `run_pass_1_baseline` through `run_pass_9_adversarial_cfo` in order, combines all dictionaries into `master_results`, and writes `outputs/ten_pass_results.json`.

---

### 4.5 `train_gpu_suite.py`: GPU Models, Backpropagation, and Live Bandits

Location: `src/shopsphere_ab/train_gpu_suite.py`

#### Step A: Pre-Click Feature Engineering (`build_rich_features`, lines 61-90)
Turns raw fields into `CAT_COLS` (8 text columns: `device`, `browser`, `operating_system`, `device_model`, `protocol`, `ip_prefix`, `os_x_browser`, `device_x_browser`) and `NUM_COLS` (11 numeric columns):
- **Cyclical clock (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`):** Raw hour `23` and hour `0` look far apart numerically (`23 - 0 = 23`), even though 11:00 PM and midnight are 1 hour apart. Turning hour into `(sin, cos)` coordinates on a 24-hour clock puts 23:00 right next to 00:00.
- `day_of_month`, `is_weekend`, `is_late_night` (`hour >= 21` or `hour <= 3`), `is_ipv6`, `browser_major` (regex-parsed Chrome/Version/Firefox/UCBrowser major number), `is_mobile_safari`, `is_windows_chrome`.
- **Important:** `make_preprocessor()` (`OneHotEncoder` + `StandardScaler`) is created fresh inside every CV fold and fitted **only on `train` rows**, never `val` rows.

#### Step B: PyTorch Neural Network & Backpropagation (`TabularResNet` + `train_pytorch_cv`, lines 118-237)

`TabularResNet` (lines 118-143) passes each input vector `x` through:
1. `input_layer`: `Linear(input_dim -> 64)` -> `BatchNorm1d(64)` -> `SiLU()` -> `Dropout(0.30)`.
2. `res_block`: two `Linear(64 -> 64)` layers with `BatchNorm1d`, `SiLU`, and `Dropout`.
3. **Skip connection (`line 142`):** `hidden = self.act(hidden + self.res_block(hidden))`. Adding the input `hidden` back to the block output creates a direct highway for gradients during backpropagation.
4. `head`: `Linear(64 -> 1)` outputting one raw score (`logit` for Track 1 classification, or predicted `log1p(rt)` for Track 3 latency).

Inside `train_pytorch_cv` (lines 181-226), for every mini-batch (`batch_size=256` in Track 1, `512` in Track 3) on `DEVICE` (`cuda`):
1. `optimizer.zero_grad()` (line 191): wipes old gradients from the previous batch.
2. `logits = model(x_train[idx])` (line 192): runs the forward pass on the RTX 5070.
3. `loss = loss_fn(logits, y_train[idx])` (line 193): `BCEWithLogitsLoss` for binary clicks, `SmoothL1Loss` for latency (resistant to 4-second spikes).
4. `loss.backward()` (line 194): computes the derivative (gradient) of `loss` with respect to every weight via reverse-mode autodiff.
5. Lines 196-203: computes the total gradient L2 norm (`sqrt(sum(grad^2))`), clips gradients at `1.0` (`clip_grad_norm_`) so noisy batches do not cause sudden jumps, and logs the norm per epoch.
6. `optimizer.step()` (line 204): updates weights using `AdamW(lr=lr, weight_decay=1e-2)`, while `CosineAnnealingLR` (line 209) smoothly cools `lr` down across epochs.
7. Lines 211-220: evaluates the validation fold inside `torch.no_grad()` and saves predictions from whichever epoch achieved the lowest `val_loss`.

#### Step C: Track 1 Results (`run_track_1_classifier_hill_climb`, lines 240-401)
Measured 5-fold out-of-fold scores on the RTX 5070 (`outputs/gpu_training_results.json`):
- `iter_0_basic_logreg` (`device + browser` only): `0.5128` ROC-AUC, `0.19693` LogLoss
- `iter_1_rich_logreg_tuned` (engineered pre-click features, `best C=0.05`): **`0.5551` ROC-AUC**, `0.19713` LogLoss
- `iter_2_xgb_cuda_tuned` (`XGBoost cuda, depth=2, reg_lambda=10.0`): `0.5197` ROC-AUC, `0.19960` LogLoss
- `iter_3_catboost_native_cat` (`CatBoost depth=4`): `0.5334` ROC-AUC, `0.19742` LogLoss
- `iter_4_lightgbm_regularized` (`LightGBM min_child_samples=40`): `0.5544` ROC-AUC, `0.19791` LogLoss
- `iter_5_pytorch_cuda_resnet` (`TabularResNet`, 40 epochs on CUDA): `0.5490` ROC-AUC, `0.20251` LogLoss
- `iter_6_ensemble_blend` (`0.594 * LogReg + 0.406 * CatBoost`): `0.5525` ROC-AUC, **best `0.19674` LogLoss**

Why did simple Logistic Regression beat heavier models? With only `210` positives across `4,200` visitors, the predictive signal is mostly additive (`iOS Safari` up, `Windows Chrome` down). Heavier nonlinear models mostly fit noise.

#### Step D: Track 2 Online Contextual Bandits (`run_track_2_contextual_bandit`, lines 404-573)
Sorts the `4,200` treatment visitors chronologically and feeds them one by one. Showing Buy Now (`action = 1`) earns `buy_now - 0.65 * max(0, request_time - 0.10)`. Compares:
- `Static Control (0%)`: `0.0` net utility
- `Static Treatment (100%)`: `74.98` net utility (`100%` show rate)
- `LinUCB`: `63.32` net utility (`53.55%` show rate)
- `Thompson Sampling (OS x Browser)`: `40.90` net utility (`50.93%` show rate)
- `PyTorch Neural Bandit (cuda)`: `29.92` net utility (`37.86%` show rate, `412` replay backprop updates)

At `lambda = 0.65`, showing Buy Now almost everywhere is still positive on average, which is why Static 100% won Track 2. Track 3 / Frontier Sweep (`grokking_and_bandit_sweep.py`) shows what happens when latency penalty rises (`lambda >= 1.0`).

#### Step E: Track 3 Server Latency Predictor (`run_track_3_latency_predictor`, lines 576-693)
Predicts `log1p(request_time)` across all `10,000` requests (because `cta`, `variant`, and `status_code` directly govern server speed):
- `CatBoost Regressor`: **`45.78 ms` MAE**, `143.14 ms` RMSE, **`0.5856` `R^2(log)`**
- `PyTorch TabularResNet (cuda)`: `45.81 ms` MAE, `144.90 ms` RMSE, `0.5737` `R^2(log)`
- `XGBoost Regressor (cuda)`: `46.46 ms` MAE, `145.44 ms` RMSE, `0.5777` `R^2(log)`
- `Ridge Regression`: `47.23 ms` MAE, `147.74 ms` RMSE, `0.5719` `R^2(log)`
- Slow-spike (`> 500 ms`, `159` positives) classification: `LogisticRegression` **`0.9199` ROC-AUC** (`0.7071` PR-AUC), `XGBoost (cuda)` `0.9168` ROC-AUC (`0.7054` PR-AUC).

---

### 4.6 `grokking_and_bandit_sweep.py`: The 1,200-Epoch Test and Latency-Cost Sweep

Location: `src/shopsphere_ab/grokking_and_bandit_sweep.py`

1. **`run_grokking_stress_test` (lines 32-136):**
   Trains a `TabularResNet(hidden_dim=128, dropout=0.10)` for `1,200` full-batch epochs on an 80/20 split (`3,360` train / `840` val) on the RTX 5070 with standard weight decay (`0.01`) and heavy weight decay (`0.15`):
   - `wd_0.01_standard`: `final_train_auc = 0.9994`, `final_val_auc = 0.5148` (best `0.5656`, `final_val_loss = 0.86132`)
   - `wd_0.15_heavy_grokking`: `final_train_auc = 0.9993`, `final_val_auc = 0.4805` (best `0.5659`, `final_val_loss = 0.68475`)
   - Validation segment oracle ceiling: `0.5429`.
   **Why this proves grokking is not needed here:** Grokking happens on deterministic rules (like modular arithmetic) where zero training error plus weight decay forces a hidden rule to emerge. Human clicks are noisy even inside the best segment (`85%` of Mobile Safari still clicks Add to Cart), so 1,200 epochs only memorizes random noise.

2. **`run_bandit_cost_frontier` (lines 139-219):**
   Sweeps `lambda` across `[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]` (from `outputs/grokking_and_bandit_results.json`):
   - `lambda = 0.0`: `Static 100% = 210.0`, `LinUCB = 210.0`, `TS = 194.0`
   - `lambda = 0.5`: `LinUCB = 106.67` passes `Static 100% = 106.14` (`crossover_lambda = 0.5`)
   - `lambda = 1.0`: **`TS = 12.14`** and `LinUCB = 6.12` crush `Static 100% = 2.27` (**5.3x** higher net utility, showing Buy Now to `35.12%` of visitors)
   - `lambda = 1.5`: `Static 100%` crashes to `-101.59`, while `TS` limits loss to `-6.61` (`23.4%` show rate)

---

### 4.7 `charts.py`, `dashboard.html`, Notebooks, and Tests

- **`src/shopsphere_ab/charts.py`:** Renders 6 dark-theme charts into `outputs/charts/`:
  - `01_causal_within_ios_and_eb_shrinkage.png`
  - `02_sre_endpoint_latency_forensics.png`
  - `03_bayesian_posterior_and_sequential_peeking.png`
  - `04_ml_benchmark_leakage_and_denominator_bounds.png`
  - `05_gpu_training_results.png`
  - `06_grokking_and_bandit_frontier.png`
- **`outputs/dashboard.html`:** Standalone HTML/CSS/JS file you can open directly in Chrome/Edge. Contains KPI cards, an interactive `lambda` slider for the bandit policy table, an interactive missing-denominator CTR calculator, and all 6 chart PNGs.
- **`notebooks/shopsphere_simple_submission.ipynb`:** Generated by `scripts/build_simple_notebook.py`. Six short cells (~15-35 lines each) covering log parsing, baseline bar chart + Fisher test, same-phone iOS + latency checks, Logistic vs XGBoost + leakage demo, 15-line Thompson Sampling, and all 8 prof answers. Runs locally or in Google Colab with zero external imports from `src/`.
- **`notebooks/shopsphere_10_pass_master_analysis.ipynb`:** Generated by `scripts/build_colab_notebook.py`. Full 10-pass standalone Colab version including the PyTorch MLP neural net, OLS negative-probability check, and full missing-denominator grid.
- **`tests/test_ten_pass_forensics.py`:** 4 pytest tests checking log parsing (`0` unparsed), `4,200` visitors, `0` crossover, `14.93%` vs `4.29%` within-iOS split, `106` vs `53` slow requests, ML leakage invariants, GPU JSON integrity, and zero Unicode em/en dashes in `README.md` / `LINKEDIN_POST.md`.

---

## 5. Cookbook: How to Change Code and Add Your Own Features

### Recipe 1: Add a new column extracted from the raw logs (Example: `is_http3`)
1. Open `src/shopsphere_ab/parser.py` inside `read_nginx_log` (around line 119).
2. Add one line:
   ```python
   click_frame["is_http3"] = click_frame["protocol"] == "HTTP/3.0"
   ```
3. Every single downstream pass (`passes_core.py`, `passes_advanced.py`, `train_gpu_suite.py`) immediately receives `is_http3` inside `datasets.combined_clicks` and `datasets.treatment_visitors`.

### Recipe 2: Add a brand-new check ("Pass 11") and test it
1. Write a new function in `src/shopsphere_ab/passes_advanced.py`:
   ```python
   def run_pass_11_http3_check(datasets: ExperimentDatasets) -> dict[str, Any]:
       tv = datasets.treatment_visitors
       summary = tv.groupby("protocol")["is_buy_now"].agg(["count", "sum", "mean"])
       return {"protocol_breakdown": summary.round(4).to_dict(orient="index")}
   ```
2. Import and call it inside `run_all_passes()` in `src/shopsphere_ab/pipeline.py`, adding `"pass_11_http3": pass_11` to `master_results`.
3. Add an `assert` in `tests/test_ten_pass_forensics.py` and run `pytest` to verify.

### Recipe 3: Add a new feature to the ML models (without accidentally cheating)
1. Open `src/shopsphere_ab/train_gpu_suite.py` and edit `build_rich_features()` (lines 61-90).
2. Add your new column name to either `CAT_COLS` (lines 93-102, if it is text) or `NUM_COLS` (lines 103-115, if it is a number).
3. **Leakage Check Rule:** Ask yourself one question before adding any column to Track 1: *"Was this value already known BEFORE the user clicked the button?"*
   - `user_agent`, `ip`, `device`, `browser`, `timestamp`, `protocol`, `referrer` -> **YES (safe)**.
   - `request_time`, `status`, `bytes`, `request_id` -> **NO (server response values; NEVER put these in Track 1!)**.

### Recipe 4: Change the Bandit Reward Formula
1. Open `src/shopsphere_ab/train_gpu_suite.py` lines 410-413:
   ```python
   latency_penalty_weight = 0.65
   excess_latency = np.maximum(0.0, tv["request_time"].to_numpy() - 0.10)
   buy_now_flag = tv["is_buy_now"].astype(float).to_numpy()
   realized_reward_show = buy_now_flag - latency_penalty_weight * excess_latency
   ```
2. For example, if you also want to penalize HTTP server errors (`status >= 500`), subtract `0.5 * (tv["status"] >= 500).astype(float).to_numpy()`.
3. Re-run `python -m shopsphere_ab.train_gpu_suite` and then regenerate Chart 5 (`python -m shopsphere_ab.charts` or `plot_chart_5_gpu_training`).

### Recipe 5: Rebuild the Notebooks After Editing Builder Scripts
If you change `scripts/build_simple_notebook.py` or `scripts/build_colab_notebook.py`, regenerate the `.ipynb` file by running:

```bash
python scripts/build_simple_notebook.py
```

And test every cell non-interactively before submitting:

```bash
cd notebooks
python -c "import matplotlib; matplotlib.use('Agg'); import nbformat; nb=nbformat.read('shopsphere_simple_submission.ipynb', as_version=4); ns={}; [exec(c.source, ns) for c in nb.cells if c.cell_type=='code']"
```

### Recipe 6: Run the Full Local Verification Suite

On Windows PowerShell:
```powershell
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.pipeline
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/ -v
```

On Linux / macOS bash:
```bash
PYTHONPATH=src python3 -m shopsphere_ab.pipeline
PYTHONPATH=src python3 -m shopsphere_ab.charts
PYTHONPATH=src python3 -m pytest tests/ -v
```

---

## 6. Common Mistakes and How to Avoid Them

1. **Forgetting `sort_values("timestamp")` before `drop_duplicates(..., keep="first")`:**
   Without sorting chronologically first, `keep="first"` keeps whichever row appeared earlier in the file rather than the visitor's actual first click.
2. **Putting `OneHotEncoder` or `StandardScaler` outside cross-validation:**
   If you call `scaler.fit_transform(X)` on the whole dataset before `StratifiedKFold`, validation fold statistics leak into training. Always put preprocessing inside a `Pipeline` or fit inside the fold loop.
3. **Including `request_time` when predicting `buy_now`:**
   Gives a fake `~0.85` ROC-AUC because `/api/v1/checkout/buy-now` is 1.94x slower than Add to Cart.
4. **Using raw accuracy on a 5% class imbalance:**
   Predicting `0` ("Add to Cart") for every single visitor already gets `95%` accuracy while catching zero Buy Now users. Always use `ROC-AUC`, `PR-AUC`, and `LogLoss`.
5. **Trusting `0%` or `33%` rates on 3-person segments:**
   In small browser cells (`desktop | safari`, `n=5`), `0/5` does not mean `0%` true rate. Check Wilson intervals (`passes_core.py`) or Empirical Bayes shrinkage (`passes_core.py` Pass 5).
6. **Forgetting `PYTHONPATH=src` when running modules:**
   Python needs `src` on `PYTHONPATH` to resolve `from shopsphere_ab.parser import ...`.

---

## 7. Live Hackathon Demo Playbook (Show, Run, and Edit on the Spot)

Use this exact checklist if your professor treats the review like a live hackathon and asks to see the raw files, run the code in front of him, and tweak things live.

### 7.1 30-Second Pre-Flight Setup (Before He Walks Over)
Have these three windows open:
1. **Browser tab:** Open `outputs/dashboard.html` directly (double-click the file or drag it into Chrome/Edge).
2. **Notebook:** Open `notebooks/shopsphere_simple_submission.ipynb` in VS Code, Jupyter, or Google Colab (with both `.log` files ready if using Colab).
3. **Terminal:** Open a terminal at the repo root (`E:\shopsphere-ab-forensics` on Windows, or `/mnt/e/shopsphere-ab-forensics` on Linux) with `PYTHONPATH` already set:
   - Windows PowerShell:
     ```powershell
     cd E:\shopsphere-ab-forensics
     $env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
     ```
   - Linux / macOS bash:
     ```bash
     cd /mnt/e/shopsphere-ab-forensics
     export PYTHONPATH=src
     ```

### 7.2 Minute-by-Minute 5-Minute Live Demo Script

#### Minute 0:00 to 0:45 - Show the Raw Logs First
Run a command to print the first 2 lines of each raw file so he sees you are parsing real Nginx text, not a pre-cleaned CSV:
- Windows PowerShell:
  ```powershell
  Get-Content data\control_add_to_cart_access.log -TotalCount 2
  Get-Content data\treatment_add_to_cart_buy_now_access.log -TotalCount 2
  ```
- Linux / macOS bash:
  ```bash
  head -n 2 data/control_add_to_cart_access.log
  head -n 2 data/treatment_add_to_cart_buy_now_access.log
  ```
Point out three things directly in the raw text:
- Control lines end with `browser=chrome` (no `cta=`), while treatment lines end with `cta=add_to_cart` or `cta=buy_now`.
- Every line has `rt=...` (server time) and `visitor_id=v_...`.
- Nobody who left without clicking is in these files.

#### Minute 0:45 to 1:45 - Run the Pipeline and Automated Tests Live
Run both commands back-to-back (~8 seconds total):
- Windows PowerShell:
  ```powershell
  E:\Python312\python.exe -m shopsphere_ab.pipeline
  E:\Python312\python.exe -m pytest tests/ -v
  ```
- Linux / macOS bash:
  ```bash
  python3 -m shopsphere_ab.pipeline
  python3 -m pytest tests/ -v
  ```
Show him the printed numbers:
- `14.93%` Mobile Safari vs `4.67%` Other
- `14.93%` vs `4.29%` within iPhone alone
- `1.94x` Buy Now median latency slowdown
- `0.99999` Bayesian `P(Safari > Other)`
- `0.5625` honest LogReg vs `0.8592` leaked XGBoost
- `4 passed` in `pytest` (proving zero unparsed lines, zero crossover, and reproducible numbers).

#### Minute 1:45 to 3:00 - Run the 6-Cell Notebook Live
Click **Run All** on `notebooks/shopsphere_simple_submission.ipynb` (takes ~3 seconds locally) and walk down the 6 outputs:
- **Cell 1:** `5000 ctrl, 5000 treat | Crossover: 0`
- **Cell 2:** `14.93%` vs `4.67%`, Fisher `p = 7.89e-06`, and the zero-based bar chart
- **Cell 3:** iPhone-only Safari `14.93%` vs Chrome `4.29%` (`p = 0.0033`) and Buy Now `0.149s` vs Add to Cart `0.077s`
- **Cell 4:** Logistic Regression `0.5718` vs XGBoost `0.5647` vs Leaked XGBoost `0.8436`
- **Cell 5:** 15-line Thompson Sampling (`12.14` vs `2.27` Static 100%)
- **Cell 6:** All 8 assignment questions answered cleanly.

#### Minute 3:00 to 4:15 - Switch to `outputs/dashboard.html` and Move the Sliders Live
1. Drag the **Latency Penalty (`lambda`)** slider from `0.0` -> `1.0` -> `1.5`. Show him how `Windows | chrome (n=244, 1.64%)` flips from green `SHOW BUY NOW` to red `HIDE BUY NOW`, while `iOS | safari (14.93%)` stays green.
2. Drag the **Control Page Views** and **Treatment Page Views** sliders to `40,000` and `50,000` to show visually how `4,200` clicks in both groups can still mean `-2.10 pp` lower click-through rate.

#### Minute 4:15 to 5:00 - Close on the Engineering Decision
"Do not roll Buy Now out globally yet. First optimize `/api/v1/checkout/buy-now` so its median latency drops from 149ms back near 77ms, add page-view exposure logging so we have the denominator, and then run a 2-week randomized test with Mobile Safari tracked as a key segment."

---

### 7.3 5 On-the-Spot Code Tweaks If the Prof Challenges You Live

Keep these 1-to-4-line snippets ready to run right in front of him if he says "what happens if we change X?":

1. **Challenge: "What if you kept the LAST click instead of the FIRST click?"**
   In Cell 1 of `shopsphere_simple_submission.ipynb`, change `keep='first'` to `keep='last'` and re-run Cell 1 + Cell 2. Because `0` out of `736` repeat treatment visitors ever switched buttons, the rates stay **`14.93%` vs `4.67%`**, proving deduplication choice does not distort the result.

2. **Challenge: "Show me the full OS x Browser table right now, not just iPhones!"**
   Run in a new notebook cell (or `python -c` after loading `tv`):
   ```python
   print(tv.groupby(["os", "device", "browser"])["buy_now"].agg(["count", "sum", lambda s: round(s.mean()*100, 2)]))
   ```
   Point out `Windows desktop chrome` (`4 / 244 = 1.64%`) vs `macOS desktop chrome` (`16 / 250 = 6.40%`) and `iOS mobile safari` (`20 / 134 = 14.93%`).

3. **Challenge: "Check HTTP error rates (`4xx` / `5xx`) by button right now!"**
   Run:
   ```python
   print(pd.crosstab([clicks["variant"], clicks["cta"]], clicks["status"]))
   ```
   Shows `243 / 250` (`97.2%`) HTTP `201` on `buy_now` vs `4,563 / 4,750` (`96.1%`) on treatment `add_to_cart`, proving the issue with `buy_now` is **speed**, not crash rate.

4. **Challenge: "Run the paper-slips-in-a-hat simulation live without `fisher_exact`!"**
   Run:
   ```python
   rng = np.random.default_rng(42)
   hat = np.array([1] * 210 + [0] * 3990)
   hits = sum(rng.choice(hat, size=134, replace=False).sum() >= 20 for _ in range(10_000))
   print(f"Lucky 20+ out of 10,000 draws: {hits} (simulated p <= {max(hits, 1)/10000:.4f})")
   ```

5. **Challenge: "Show me which features Logistic Regression actually weights highest!"**
   Run in terminal (uses saved pipeline):
   ```powershell
   E:\Python312\python.exe -c "import json; r=json.load(open('outputs/ten_pass_results.json')); print('TOP +:', r['pass_6_ml_leakage']['top_positive_odds_ratios'][:3]); print('TOP -:', r['pass_6_ml_leakage']['top_negative_odds_ratios'][-3:])"
   ```
   Shows the exact learned odds multipliers from `pass_6_ml_leakage` in under 1 second.
