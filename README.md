# ShopSphere A/B Test: 10-Pass Analysis & RTX 5070 ML Benchmarks

End-to-end Python analysis of 10,000 raw Nginx access-log click requests from an e-commerce product-page A/B test (Control: `Add to Cart` only vs Treatment: `Add to Cart + Buy Now`).

This repo parses the raw logs, tests causal confounders on the same phone hardware, audits server endpoint latency, benchmarks Logistic Regression, XGBoost, CatBoost, LightGBM, and a PyTorch CUDA ResNet, runs a 1,200-epoch grokking stress test, and trains online contextual bandits.

## Key Findings (Measured on Real Logs)

| Check | Result | Why It Matters |
| :--- | :--- | :--- |
| **Same-Phone iOS Split** | iOS Safari `14.93%` (`20/134`) vs iOS Chrome `4.29%` (`6/140`), `p = 0.0033` | Rules out simple iPhone ownership/wealth confounding: Safari beats Chrome **3.48x** on the exact same phones. |
| **Buy Now Server Speed** | `149 ms` median vs `77 ms` Add to Cart (**1.94x slower**); `>500 ms` spikes doubled (`106` vs `53`) | Variant-level medians hide a real checkout-endpoint bottleneck. |
| **Repeat-Click Lock-In** | `736` repeat visitors clicked 2-4 times; **0 switched buttons** | Confirms stable visitor preference and why first-click deduplication is required. |
| **Pre-Click ML Ceiling** | Tuned LogReg `0.5551` AUC > LightGBM `0.5544` > PyTorch ResNet `0.5490` | Pre-click browser/device fields only carry weak individual signal; adding `request_time` leaks `0.8592` fake AUC. |
| **1,200-Epoch Grokking Test** | Train AUC hits `0.9994`, Val AUC stays at `0.5148` (`0.4805` with `wd=0.15`) | Proves grokking fails on stochastic user clicks because there is no hidden deterministic rule to discover. |
| **Bandit Cost Frontier** | At latency penalty `lambda = 1.0`, Thompson Sampling (`12.14`) beats Static 100% (`2.27`) by **5.3x** | Selective targeting protects net utility when slow checkouts are costly. |

## Visual Results

### 1. Same-Phone iOS Check & Small-Group Adjustment
![Same-Phone iOS Check](outputs/charts/01_causal_within_ios_and_eb_shrinkage.png)

### 2. Buy Now Server Speed & Slow-Request Spikes
![Server Latency](outputs/charts/02_sre_endpoint_latency_forensics.png)

### 3. Model Comparison, Target Leakage Trap & Missing Page Views
![ML Benchmark and Denominator Bounds](outputs/charts/04_ml_benchmark_leakage_and_denominator_bounds.png)

### 4. RTX 5070 GPU Training & Backpropagation Curves
![GPU Training Results](outputs/charts/05_gpu_training_results.png)

### 5. 1,200-Epoch Grokking Test & Bandit Cost Frontier
![Grokking and Bandit Frontier](outputs/charts/06_grokking_and_bandit_frontier.png)

## Architecture

- `src/shopsphere_ab/parser.py` - Regex Nginx parser, User-Agent OS/model extraction, first-click deduplication.
- `src/shopsphere_ab/passes_core.py` - Baseline Fisher test, repeat-click audit, iPhone Safari vs Chrome check, endpoint speed, Bayesian posterior.
- `src/shopsphere_ab/passes_advanced.py` - Pre-click vs leaked ML check, 10,000-iteration bootstrap, missing page-view bounds, 8 rubric answers.
- `src/shopsphere_ab/train_gpu_suite.py` - GPU training suite (Track 1 classifier hill-climb, Track 2 Thompson Sampling / LinUCB / Neural Bandit, Track 3 latency predictor) with PyTorch backpropagation & gradient L2 norm logging.
- `src/shopsphere_ab/grokking_and_bandit_sweep.py` - 1,200-epoch grokking stress test and bandit latency-cost frontier.
- `outputs/dashboard.html` - Interactive single-file HTML dashboard with live bandit and CTR simulators.
- `notebooks/shopsphere_simple_submission.ipynb` - Clean 6-cell standalone Colab notebook for class submission.
- `notebooks/shopsphere_10_pass_master_analysis.ipynb` - Full 10-pass Colab notebook.
- `docs/FIRST_PRINCIPLES_GUIDE.md` - Complete first-principles walkthrough of the entire codebase, math, and modification recipes.

## Quick Start

```powershell
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.pipeline
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/ -v
```
