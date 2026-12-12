# ShopSphere A/B Test: 10-Pass Multi-Framing Forensic Analysis

Production-grade Python package, visual suite, and Colab-ready notebook analyzing the ShopSphere BrewCraft Kettle Nginx A/B logs across 10 progressively deeper analytical passes and thinking modes.

## Quick Start

```powershell
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.pipeline
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/
```

## Project Layout

- `data/` - Control and treatment Nginx access logs (5,000 requests each).
- `src/shopsphere_ab/parser.py` - Regex log parser, User-Agent OS enrichment, first-click deduplication.
- `src/shopsphere_ab/passes_core.py` - Passes 1 to 5 (Baseline, Forensics, Within-iOS Causal, SRE Latency, Bayesian Shrinkage).
- `src/shopsphere_ab/passes_advanced.py` - Passes 6 to 9 (ML/XGBoost/MLP/Leakage, Bootstrap/Peeking/Power, UX Denominator Bounds, Adversarial CFO Governance).
- `src/shopsphere_ab/charts.py` - 4 publication-grade forensic figures under `outputs/charts/`.
- `notebooks/shopsphere_10_pass_master_analysis.ipynb` - Self-contained Google Colab master notebook.
- `tests/test_ten_pass_forensics.py` - Automated verification suite.
