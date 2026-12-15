# Assignment Coverage & Beyond (Simple First-Principles Breakdown)

Live View: **https://shopsphereforensics.vercel.app/#beyond**

This page compares **everything the assignment `.docx` asked for** against **what our project delivered and uncovered beyond the basics**. Written in plain everyday words.

---

## 1. Exact Problem Statement & Requirements (From the Assignment Guide)

- **Problem Statement:** *"In this exercise, you will study two versions of a product page for the fictional ShopSphere store. The control page has an Add to Cart button. The treatment page also has a Buy Now button. You will use Python to read the accompanying Nginx web logs and investigate how visitors used the two buttons."*
- **Question the data CAN answer:** *"Among visitors who clicked a CTA on the treatment page, were Mobile Safari visitors more likely than other visitors to choose Buy Now?"*
- **Question the data CANNOT answer:** *"Did adding Buy Now increase the percentage of all page visitors who took a purchase action? Page-view data would be needed to answer it."*
- **Main limitation:** *"The two log files contain button clicks. They do not contain every product-page view... Here we have the numerator, the clicks, but not the denominator, the page views."*

### Exact 13-Item Submission Checklist
1. Describe the intended difference between the control and treatment pages.
2. State the research question that the available logs can answer.
3. Parse both log files into DataFrames.
4. Verify row counts, device balance, browser balance, and absence of crossover.
5. Explain why the visitor is the main unit of analysis.
6. Use the first CTA click to create one row per visitor.
7. Calculate overall Buy Now uptake in the treatment.
8. Compare Mobile Safari with other treatment visitors.
9. Report the percentage-point difference and relative rate.
10. Include a zero-based bar chart.
11. Explain the Fisher-test p-value in ordinary language.
12. Check server success rates and request times.
13. State what cannot be concluded without page-view and purchase data.

---

## 2. Did We Satisfy Every Requirement Cleanly? (13 / 13 Audit)

Yes. Every check in the `.docx` matches cleanly inside [analysis.py](file:///E:/shopsphere-ab-forensics/src/shopsphere_ab/analysis.py) and our 6-cell notebook:

- **Control vs Treatment & counts:** `5,000` clicks in Control (`Add to Cart` only) vs `5,000` clicks in Treatment (`Add to Cart` + `Buy Now`), **`0` unparsed lines**, **`0` crossover visitors** between arms.
- **Device & browser balance:** Both logs have **`4,000` mobile / `1,000` desktop** clicks (`device_balance`) and matching browser shares (`browser_mix_pct`).
- **One row per visitor (`keep="first"`):** Collapses `5,000` clicks -> **`4,200` unique visitors** per arm (`210` Buy Now = **`5.00%`**, `3,990` Add to Cart = **`95.00%`**).
- **Mobile Safari vs Everyone Else:** **`14.93%`** (`20/134`) vs **`4.67%`** (`190/4,066`) = **`+10.25 pp`** exact (`10.26` if subtracting rounded `14.93 - 4.67`), **`3.19x` rate**, **zero-based bar chart** (`ylim(0, 18)`), **Fisher `OR = 3.579`**, **`p = 7.89e-6`** (`< 8` times in a million by hat-draw luck).
- **Coarse server guardrails (`Step 20`):** Control **`96.30%`** HTTP success (`0.075s` median, `0.172s` p95) vs Treatment **`96.12%`** (`0.080s` median, `0.200s` p95).
- **Missing denominator:** Documented + modeled with the live **Missing Page-View Simulator** showing true lift swings from `-11.6 pp` to `+11.6 pp`.

---

## 3. Five Big Things We Uncovered Beyond the Basic Guide

### 1. The Hidden `1.94x` Buy Now Server Bug (Missed by Step 20)
The basic guide only checked overall `Control` (`0.075s`) vs `Treatment` (`0.080s`) and concluded speeds looked fine. Why? Because `95%` of Treatment clicks still hit `Add to Cart`. Once we split server timing by button:
- `/api/v1/checkout/buy-now` took **`0.149s` median (`1.94x` slower** than `0.077s` Add to Cart, Mann-Whitney U `p = 5.38e-81`).
- Slow spikes over half a second (`> 500ms`) **doubled (`106` vs `53`)**.

### 2. Testing the "Rich iPhone Buyer" Excuse on Identical Hardware
Instead of stopping at "we cannot prove causality," we checked **only iPhone (`iOS`) visitors**:
- **`iOS Safari`:** **`14.93%`** (`20/134`) vs **`iOS Chrome`:** **`4.29%`** (`6/140`) = **`3.48x` gap** (`p = 0.00335`) on the exact same phones. That points straight to Safari's in-browser checkout UX, not phone price.

### 3. Proving Repeat Clickers Never Changed Their Mind (`0 / 736`)
We audited all **`736` Treatment repeat clickers** (`800` extra clicks). Exactly **`0` out of `736` ever switched buttons**, so keeping the first click vs last click gives the exact same rates. Also added **Wilson 95% bounds** (`0/5` -> `0% to 43.45%` instead of fake `0% to 0%`) and **40-visitor shrinkage** toward `5%`.

### 4. Testing Real ML, Catching OLS Failure, Target Leakage & Zero Grokking
- **OLS Linear Regression broke:** Straight-line math predicted **`57` impossible negative probabilities** (down to `-4.01%`), while **Logistic Regression** bends guesses cleanly inside `0%-100%` (**Chart 7**).
- **Simple beat complex:** Across 8 models (`LogReg 0.5625`, `PyTorch 0.5636`, `LightGBM 0.5544`, `Ensemble 0.5525`, `ResNet 0.5490`, `XGBoost 0.5457`, `CatBoost 0.5334`), all pre-click models stopped near `~0.56` because server logs miss buyer intent.
- **Target Leakage trap:** Including post-click `request_time` fakes **`0.8630` AUC** by peeking at the slower Buy Now server clock.
- **Grokking test (`1,200` epochs, RTX 5070):** Memorized train noise (`0.9993`) while unseen visitors stayed random (`0.4805`).

### 5. Live Bandit Routing Beats Showing Buy Now Everywhere (`5.3x`)
When slow checkouts carry a latency penalty (`lambda = 1.0`), hiding `Buy Now` on low-click desktop segments like `Windows | chrome` (`1.64%`) while keeping it ON for `Mobile Safari` (`14.93%`) raises net utility **`5.3x`** (**Thompson Sampling `12.14` vs Static `100%` `2.27`**).

---

## 4. All 8 Official Questions (Simple Answer + Beyond Proof + Say Out Loud)

1. **"What does one row in the original log represent?"**
   - **Simple answer:** One HTTP `POST` click request (`Add to Cart` or `Buy Now`), not a person and not a page view.
   - **Beyond proof:** Split every raw field into *known before click* vs *recorded after click* (`status`, `bytes`, `request_time`) to stop target leakage.
   - **Say out loud:** *"Each row is one server click event, not a unique person or page view, and server timing fields only happen after the click."*

2. **"Why are there 5,000 clicks but only 4,200 visitors in each variant?"**
   - **Simple answer:** Some visitors clicked more than once (`736` repeat clickers added `800` extra clicks).
   - **Beyond proof:** Checked whether any repeat visitor switched CTA buttons: **`0` out of `736` switched**.
   - **Say out loud:** *"736 visitors clicked two to four times, adding 800 extra clicks, and zero of them switched buttons."*

3. **"Why do we keep only the first CTA click for the main analysis?"**
   - **Simple answer:** Users were split by `visitor_id`; keeping 1 click per visitor prevents repeaters from distorting counts or breaking test independence.
   - **Beyond proof:** Proved `keep="first"` and `keep="last"` return identical numbers (`14.93%` vs `4.67%`).
   - **Say out loud:** *"Keeping one click per visitor keeps statistical tests fair, and because zero repeaters switched buttons, first vs last click gives identical rates."*

4. **"What percentage of treatment visitors selected Buy Now?"**
   - **Simple answer:** `210 / 4,200` = **`5.00%`** (`3,990` clicked `Add to Cart`).
   - **Beyond proof:** Mapped every `OS x device x browser` segment (`14.93%` Mobile Safari down to `1.64%` Windows Chrome) with Wilson error bars.
   - **Say out loud:** *"Overall Buy Now uptake is 5.00% (210 of 4,200), ranging from 14.93% on Mobile Safari down to 1.64% on Windows Chrome."*

5. **"How does the Mobile Safari selection rate compare with the rate for other visitors?"**
   - **Simple answer:** **`14.93%`** (`20/134`) vs **`4.67%`** (`190/4,066`) = **`+10.25 pp`** (`3.19x`).
   - **Beyond proof:** Verified Bayesian credibility (`P(Safari > Other) = 0.99999`, `[+5.16, +17.25]` pp) and 40-visitor shrinkage (`12.64%`).
   - **Say out loud:** *"Mobile Safari is 14.93% vs 4.67% for everyone else - over 3x higher (+10.25 percentage points)."*

6. **"What does a p-value below 0.05 suggest in this analysis?"**
   - **Simple answer:** `Fisher p = 7.89e-6` means seeing this gap by random sampling luck alone happens `< 8` times in a million, though it does not prove revenue lift.
   - **Beyond proof:** Confirmed with a 10,000-trial hat simulation and verified consistency across all of August 2026 (**Chart 3**).
   - **Say out loud:** *"A p-value of 7.89e-6 shows this difference is not random luck, though significance alone never proves business profit."*

7. **"Why does this result not prove that Safari caused the higher Buy Now uptake?"**
   - **Simple answer:** Visitors were randomized to the page design, not their browser; Safari users self-select.
   - **Beyond proof:** Tested `iOS Safari (14.93%)` vs `iOS Chrome (4.29%)` on the exact same iPhones (`p = 0.00335`), ruling out phone hardware while still noting browser choice is observational.
   - **Say out loud:** *"People chose their own browser rather than being randomized to Safari. Even on identical iPhones, Safari beat Chrome 3.48x (14.93% vs 4.29%), pointing to Safari UX while still stopping short of causal proof."*

8. **"What extra data would be required to measure product-page conversion?"**
   - **Simple answer:** Total product-page views (`denominator` including non-clickers) plus completed purchase / revenue records tied by `visitor_id`.
   - **Beyond proof:** Exposed the **`1.94x` Buy Now slowdown (`149ms` vs `77ms`)** that also needs fixing + logging, and built live Page-View and Bandit simulators on Tab 1.
   - **Say out loud:** *"We need total page-view impressions and completed orders tied by visitor ID, plus backend speed tuning on the Buy Now endpoint before rolling out globally."*
