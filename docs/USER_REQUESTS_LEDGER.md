# ShopSphere A/B Forensics - Continuous Project Request Ledger

Repository: `E:\shopsphere-ab-forensics` (`https://github.com/AmSach/shopsphere-ab-forensics` | Live: `https://shopsphereforensics.vercel.app`)

Tracks every user prompt, milestone, commit, and subagent delegation across **all conversations** working on this repository.

---

## 1. Project Requests Across Conversations & Prompts

| ID | Session / Origin | Plain-English Ask | Status | Deliverables / Commits | Verification Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SHOP-001` | Conv `44787276` (Prompts 1-4) | Build initial A/B probability curve + 10-pass multi-framing forensic analysis of Control vs Treatment Nginx logs (`E:\shopsphere-ab-forensics`) without buzzword fluff | `[DONE]` | Commit `78b4818`, initial charts & passes | `0` unparsed rows across `10,000` log lines; `4,200` unique visitors/arm |
| `SHOP-002` | Conv `44787276` (Prompts 5-10) | Train real ML/neural models with gradient backprop on ChaosForce RTX 5070 GPU, test whether grokking increases accuracy, and humanize LinkedIn/README/notebook | `[DONE]` | Commits `0a8fdea`..`c6f2804`, `outputs/gpu_training_results.json`, `outputs/grokking_and_bandit_results.json`, `outputs/dashboard.html`, `LINKEDIN_POST.md` | RTX 5070 `116.09s`: LogReg `0.5551` beat XGBoost/CatBoost/ResNet; `1,200`-epoch grokking memorized train (`0.9993`) while val stayed noise (`0.4805`); Thompson Sampling `12.14` vs Static `2.27` at `lambda=1.0` |
| `SHOP-003` | Conv `44787276` (Prompts 11-23) | Explain all models, architectures, code wiring, libraries, first-principles reinvention, professor rubric questions, `cross_val_predict`, and write an ultra-detailed single-doc beginner guide + live demo playbook | `[DONE]` | Commits `d405c81`..`e676f46`, `docs/FIRST_PRINCIPLES_GUIDE.md`, `notebooks/shopsphere_simple_submission.ipynb` | Executed all notebook cells cleanly; `FIRST_PRINCIPLES_GUIDE.md` covered all 9 sections |
| `SHOP-004` | Conv `44787276` (Prompt 24) | Host the interactive ShopSphere dashboard live on Vercel | `[DONE]` | Commit `3da2c3a`, `vercel.json`, `.vercelignore`, `outputs/dashboard.html` | Deployed live to `https://shopsphereforensics.vercel.app` (`200 OK`) |
| `SHOP-005` | Conv `44787276` (Prompts 25-28) | Simplify entire codebase (`7` Python modules -> `4`), explain Wilson/protocol/shrinkage/models in first principles, and add "Purpose, What We Found, How This Helps" across live website, README, and handbook | `[DONE]` | Commit `e8b402a`, `src/shopsphere_ab/{__init__,parser,analysis,bandits_and_nn,charts}.py`, `tests/test_analysis.py`, `README.md`, `outputs/dashboard.html`, `docs/FIRST_PRINCIPLES_GUIDE.md` | `3 passed in 9.30s`; Vercel `dpl_3KkUchzUVZDnsJutUCFozZ8cenMN` `READY`, live `200 OK` |
| `SHOP-006` | Conv `44787276` (Prompt 29) | Rewrite dense Wilson CI & LogReg-vs-XGBoost Q&As in zero-jargon everyday words + add spoken presentation scripts inside `FIRST_PRINCIPLES_GUIDE.md` | `[DONE]` | Commit `cddf4d5`, `docs/FIRST_PRINCIPLES_GUIDE.md` (`Section 8`) | `3 passed in 15.55s` (`pytest tests/ -v`, zero dashes checked) |
| `SHOP-007` | Conv `44787276` (Prompts 30-32) | Explain `Control`, `Treatment`, `Bandits`, and dashboard simulator boxes clearly, and embed updated `FIRST_PRINCIPLES_GUIDE.md` into an interactive Second Tab ("First-Principles Handbook") on `shopsphereforensics.vercel.app` | `[DONE]` | Commits `b9ce8eb`, `84877e4`, `900c4c8`, `src/shopsphere_ab/charts.py`, `outputs/dashboard.html`, `tests/test_analysis.py` | Desktop (`1280x800`) + Mobile (`375x812`) live browser check `PASS` (`0` console errors, `0` horizontal overflow); `3 passed in 12.02s` |
| `SHOP-008` | Conv `44787276` (Prompts 33-34) | Explain OLS Linear Regression, Logistic Regression, XGBoost, CatBoost, LightGBM, PyTorch Neural Net, Bandits, and Grokking + embed exact plain-English formulas directly into code comments and Handbook Section 5 | `[DONE]` | Commit `ecb8fcd`, `src/shopsphere_ab/{analysis,bandits_and_nn}.py`, `outputs/dashboard.html`, `docs/FIRST_PRINCIPLES_GUIDE.md` | `3 passed in 12.09s`; live browser verified 6 formula `<pre>` blocks |
| `SHOP-009` | Conv `44787276` (Prompts 35-36) | Add Chart 7 on the website comparing OLS (`57` negative guesses) vs Logistic S-curve + every ML model side by side, add plain-English captions to all 7 charts, explain S-curve squishing, and fix `Copy` button top spacing | `[DONE]` | Commits `1822ddc`, `ccbc6c0`, `src/shopsphere_ab/charts.py`, `outputs/charts/07_ols_vs_logistic_and_all_models.png`, `outputs/dashboard.html`, `tests/test_analysis.py` | Visually inspected Chart 7 PNG; `3 passed in 10.02s`; live Vercel `ccbc6c0` browser check `PASS` (7/7 images `200 OK`, `+10px` Copy clearance, `0` console errors) |
| `SHOP-010` | Conv `44787276` (Prompt 39) | Separate Global Ledger (strictly global asks + Project Registry) from Per-Project Continuous Ledgers and backfill all `shopsphere-ab-forensics` prompts, commits, and subagents here | `[DONE]` | `docs/USER_REQUESTS_LEDGER.md`, Obsidian `User_Request_Ledger_And_Ask_Tracker_Rule.md`, `USER_ASK_LEDGER.md` | `sync_global_rules.py --check` `PASS`; backfilled `SHOP-001`..`SHOP-010` + subagent table |

---

## 2. Subagent Delegations Across Project History

| Parent Req | Subagent Role | Conversation ID | Model | Scope & Verified Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SHOP-007` / `SHOP-009` | `Handbook Tab Visual Verifier` (`browser`) | `5f89e0d2-a44e-42b4-86a0-450565fe0f67` | `flash` | Verified `https://shopsphereforensics.vercel.app/` across commits `b9ce8eb` -> `ccbc6c0`: Tab 1 & 2, 7/7 chart PNGs `200 OK`, sticky TOC, search, `375x812` mobile `0` overflow, `Copy` `+10px` clearance, `0` console errors | `[DONE]` |
