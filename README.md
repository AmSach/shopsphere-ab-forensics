# ShopSphere A/B Test: Simple Python Analysis & Live Dashboard

Live Dashboard: **https://shopsphereforensics.vercel.app**

## Purpose, Findings, and How This Helps

- **Purpose of the Research:** ShopSphere tested two product-page designs for the BrewCraft Kettle (`BC-K100`, Rs 4,499): Control (`Add to Cart` only) vs Treatment (`Add to Cart + Buy Now`). Using `10,000` raw Nginx click logs (`5,000` per page), this project checks which visitors actually choose Buy Now, whether the new button stresses the server, whether ML can predict or route clicks without cheating, and what cannot be proven from clicks alone.
- **What We Found:**
  - **Mobile Safari vs Everyone Else:** `14.93%` (`20/134`) vs `4.67%` (`190/4,066`), Fisher `p = 7.89e-6`.
  - **Same-Phone iPhone Check:** On iOS phones alone, Safari (`14.93%`) still beat Chrome (`4.29%`, `6/140`) by **3.48x** (`p = 0.0033`), ruling out simple iPhone ownership bias.
  - **Hidden 1.94x Server Slowdown:** Overall variant speed looked fine (`75ms` vs `80ms`), because 95% of treatment clicks were still Add to Cart. Splitting by endpoint revealed `/api/v1/checkout/buy-now` took `149ms` median (`1.94x` slower than `77ms`), and `>500ms` slow spikes doubled (`106` vs `53`).
  - **Repeat-Click Consistency:** `736` repeat visitors clicked 2-4 times and **0 switched buttons**.
  - **Honest ML & Grokking Check:** Pre-click `LogisticRegression` (`0.5625` AUC) beat `XGBoost` (`0.5457` AUC). Adding `request_time` fakes `0.8630` AUC via target leakage. A 1,200-epoch RTX 5070 grokking test memorized train (`0.9993` AUC) while validation stayed at `0.4805`.
  - **Bandit Routing Crossover:** Once slow checkouts cost `lambda = 1.0` per second over `100ms`, Thompson Sampling (`12.14`) beats showing Buy Now to everyone (`2.27`) by **5.3x** by hiding it on low-uptake groups like Windows Chrome (`1.64%`).
- **How This Helps:**
  1. Prevents shipping a `1.94x` slower checkout button globally on incomplete click-only data (`4,200` clickers per arm with zero page-view counts).
  2. Pinpoints the exact engineering fix needed first (`/api/v1/checkout/buy-now` latency + page-view and order tracking).
  3. Shows product teams how selective routing protects checkout speed on low-uptake desktop traffic while keeping Buy Now on high-uptake iOS Safari traffic.

## Key Numbers

| Check | Result |
| :--- | :--- |
| Same-Phone iOS Split | iOS Safari `14.93%` (`20/134`) vs iOS Chrome `4.29%` (`6/140`), `p = 0.0033` |
| Buy Now Server Speed | `149 ms` median vs `77 ms` Add to Cart (`1.94x` slower); `>500 ms` spikes `106` vs `53` |
| Repeat-Click Lock-In | `736` repeat visitors, `0` CTA switches |
| Pre-Click ML Ceiling | `LogisticRegression` `0.5625` AUC (`XGBoost` + `request_time` leaks `0.8630`) |
| 1,200-Epoch Grokking Test | Train `0.9993` AUC -> Val `0.4805` AUC (pure noise) |
| Bandit Cost Frontier | At `lambda = 1.0`, Thompson Sampling `12.14` vs Static 100% `2.27` (`5.3x`) |

## Visual Results

![Same-Phone iOS Check](outputs/charts/01_causal_within_ios_and_eb_shrinkage.png)
![Server Latency](outputs/charts/02_sre_endpoint_latency_forensics.png)
![ML Benchmark and Denominator Bounds](outputs/charts/04_ml_benchmark_leakage_and_denominator_bounds.png)
![GPU Training Results](outputs/charts/05_gpu_training_results.png)
![Grokking and Bandit Frontier](outputs/charts/06_grokking_and_bandit_frontier.png)

## Simple Codebase Layout

- `src/shopsphere_ab/parser.py` - Regex Nginx log parser, OS extraction, first-click deduplication (`4,200` visitors/arm).
- `src/shopsphere_ab/analysis.py` - All core stats checks (baseline, repeat clicks, iOS split, latency, Bayes shrinkage, ML + leakage, missing page views).
- `src/shopsphere_ab/bandits_and_nn.py` - Simple PyTorch neural net, Thompson Sampling sweep (`lambda = 0..3`), and latency predictor.
- `src/shopsphere_ab/charts.py` - Generates dark-theme PNG charts into `outputs/charts/`.
- `outputs/dashboard.html` - Live interactive dashboard hosted at https://shopsphereforensics.vercel.app.
- `notebooks/shopsphere_simple_submission.ipynb` - Clean 6-cell standalone Colab notebook for submission.
- `docs/FIRST_PRINCIPLES_GUIDE.md` - Complete first-principles handbook covering every file, formula, and live demo script.
- `tests/test_analysis.py` - Automated `pytest` verification checks.

## Quick Start

```powershell
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.analysis
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/ -v
```
