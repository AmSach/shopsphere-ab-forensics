# ShopSphere A/B Forensics - User Requests Ledger

| ID | Plain-English Ask | Status | Notes |
| :--- | :--- | :--- | :--- |
| `SHOP-001` | Explain `wilson_ci`, `LogisticRegression` vs `XGBoost`, and remaining technical terms in dead-simple everyday words (what/how/why + exact presentation script) and remove dense jargon from `FIRST_PRINCIPLES_GUIDE.md` | `[DONE]` (`3/3 pytest` PASS) | Rewrote Section 8 in `docs/FIRST_PRINCIPLES_GUIDE.md` with What/Why + spoken scripts |
| `SHOP-002` | Add an interactive second-tab viewer for `FIRST_PRINCIPLES_GUIDE.md` directly inside the live ShopSphere website (`outputs/dashboard.html`) | `[DONE]` (`3/3 pytest` PASS) | Synced via `charts.py`, pill tabs + sticky TOC + search + Copy buttons + `#guide` hash live in `outputs/dashboard.html` |
| `SHOP-003` | Add the exact plain-English formulas into Python/JS code comments and into the Handbook (`docs/FIRST_PRINCIPLES_GUIDE.md` + Tab 2) alongside code explanations | `[DONE]` (`3/3 pytest` PASS) | Exact formula comments added inside `analysis.py`, `bandits_and_nn.py`, `dashboard.html`, and Section 5 of `FIRST_PRINCIPLES_GUIDE.md` |
| `SHOP-004` | Add dedicated website chart for OLS Linear Regression (57 negative predictions) vs Logistic S-curve + complete side-by-side chart of every model, plus clear descriptions on all chart cards | `[DONE]` (`3/3 pytest` PASS) | Generated & visually inspected `07_ols_vs_logistic_and_all_models.png`, wired Chart 7 + captions + Copy-btn spacing into `outputs/dashboard.html` |

## Subagent Delegations
| Parent Req | Subagent Role | Conversation ID | Scope | Status |
| :--- | :--- | :--- | :--- | :--- |
| `SHOP-002` | `Handbook Tab Visual Verifier` (`browser`) | `5f89e0d2-a44e-42b4-86a0-450565fe0f67` | Verify Tab 1 + Tab 2 (`First-Principles Handbook`), sticky TOC, search, and `375x812` mobile layout on live Vercel | `[IN_PROGRESS]` |
