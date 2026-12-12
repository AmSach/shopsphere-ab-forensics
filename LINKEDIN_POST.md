I took a standard e-commerce A/B log exercise (10,000 Nginx click requests testing a "Buy Now" button next to "Add to Cart") and pushed it through 10 engineering passes plus an RTX 5070 GPU benchmark to see what actually holds up in production.

Most analyses of this dataset stop at two numbers: Mobile Safari users clicked Buy Now 14.93% of the time vs 4.67% for everyone else (p = 7.9e-6).

Digging deeper into the raw logs uncovered four things a basic notebook misses:

1. Same-phone natural experiment: A common guess is that Safari is just a proxy for iPhone owners. The logs actually contain both Safari and Chrome on iOS. On iPhones alone, Safari hit 14.93% (20/134) vs Chrome at 4.29% (6/140), a 3.48x gap on the exact same hardware (p = 0.0033).

2. Hidden 1.94x server slowdown: Variant-level median latency looked identical (75ms vs 80ms). Splitting by API endpoint exposed that /api/v1/checkout/buy-now was nearly twice as slow at the median (149ms vs 77ms), and slow requests over 500ms doubled in treatment (106 vs 53).

3. Why simpler models beat deep learning and grokking here: On strictly pre-click features (4,200 visitors, 210 Buy Now clicks), tuned L2 Logistic Regression (0.5551 OOF ROC-AUC) beat XGBoost CUDA (0.5197), CatBoost (0.5334), and a PyTorch CUDA ResNet (0.5490). Adding server response time jumps XGBoost to 0.8592 AUC, which is pure target leakage because response time happens after the click. Running the PyTorch ResNet for 1,200 epochs with heavy weight decay (0.15) pushed train AUC to 0.9993 while validation AUC stayed at 0.4805, confirming grokking does not happen on noisy human click data.

4. When contextual bandits beat static A/B testing: When slow checkouts carry a latency cost (lambda = 1.0 per second over 100ms), Thompson Sampling outperforms shipping Buy Now to 100% of users by 5.3x (12.14 vs 2.27 net utility) by hiding the button on low-uptake segments like Windows Chrome (1.64%).

5. The missing denominator: Both logs contain 4,200 clicking visitors, with zero page-view counts. Without knowing how many people saw each page, you cannot claim Buy Now lifted total conversion.

Full code, 6 charts, interactive HTML dashboard, and Colab notebook on GitHub:
https://github.com/AmSach/shopsphere-ab-forensics

#DataScience #MachineLearning #ABTesting #Python #PyTorch #MLOps
