I spent the weekend stress-testing a classic e-commerce A/B test dataset: 10,000 raw Nginx click logs comparing a single "Add to Cart" button against "Add to Cart + Buy Now".

The textbook answer stops at two numbers: Mobile Safari users clicked Buy Now 14.93% of the time vs 4.67% for everyone else (p = 7.9e-6). That sounded too clean, so I dug into the raw log fields and ran a few experiments on an RTX 5070 to see what actually holds up.

First, I wanted to test the usual excuse that Safari is just a proxy for iPhone owners. The User-Agent strings actually have both Safari and Chrome on iOS. On the exact same iPhones, Safari hit 14.93% (20/134) while iOS Chrome sat at 4.29% (6/140, p = 0.0033). Holding Apple hardware constant still leaves a 3.48x gap.

Second, variant-level server speed looked fine on the surface (75ms vs 80ms median). Once I grouped latency by API endpoint, `/api/v1/checkout/buy-now` turned out to be 1.94x slower at the median (149ms vs 77ms), and slow requests over 500ms doubled in treatment (106 vs 53).

Third, I benchmarked Logistic Regression, XGBoost CUDA, CatBoost, LightGBM, and a PyTorch ResNet to see if ML could predict who clicks Buy Now. Using strictly pre-click fields, tuned Logistic Regression won at 0.5551 ROC-AUC. Throwing `request_time` into XGBoost jumped AUC to 0.8592, which is pure leakage because server response time happens after the click. Pushing the PyTorch ResNet to 1,200 epochs with heavy weight decay (0.15) memorized the training split to 0.9993 AUC while validation stayed at 0.4805, confirming grokking fails on noisy human clicks.

Where ML actually helped was routing. Once slow checkouts carry a latency penalty (lambda = 1.0), Thompson Sampling beats showing Buy Now to 100% of users by 5.3x (12.14 vs 2.27 net utility) by hiding the button on low-uptake groups like Windows Chrome (1.64%). Also worth noting: both logs only record clicks (4,200 visitors each) with zero page-view counts, so nobody can claim total conversion lift without adding impression logging first.

Full Python package, 6 charts, interactive HTML dashboard, and Colab notebook on GitHub:
https://github.com/AmSach/shopsphere-ab-forensics

#DataScience #MachineLearning #ABTesting #Python #PyTorch
