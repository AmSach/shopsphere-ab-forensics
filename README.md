# ShopSphere A/B Test: 10-Pass Python Analysis

Python package, charts, and Google Colab notebook analyzing the ShopSphere BrewCraft Kettle Nginx A/B logs across 10 passes.

## Quick Start

```powershell
$env:PYTHONPATH="E:\shopsphere-ab-forensics\src"
E:\Python312\python.exe -m shopsphere_ab.pipeline
E:\Python312\python.exe -m shopsphere_ab.charts
E:\Python312\python.exe -m pytest tests/
```

## Project Files

- `data/` - Control and treatment Nginx access logs (5,000 requests each).
- `src/shopsphere_ab/parser.py` - Regex log parser, OS extraction, first-click deduplication.
- `src/shopsphere_ab/passes_core.py` - Passes 1 to 5 (baseline, repeat-click check, iPhone Safari vs Chrome check, Buy Now speed, Bayesian estimate).
- `src/shopsphere_ab/passes_advanced.py` - Passes 6 to 9 (Logistic vs XGBoost vs MLP vs OLS + leakage check, bootstrap & sample-size math, missing page-view bounds, recommendation & 8 rubric answers).
- `src/shopsphere_ab/charts.py` - 4 charts saved under `outputs/charts/`.
- `notebooks/shopsphere_10_pass_master_analysis.ipynb` - Self-contained Google Colab notebook.
- `tests/test_ten_pass_forensics.py` - Automated pytest checks.
