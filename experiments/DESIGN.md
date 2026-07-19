# Experiments Module Design

## 1. Why this module exists
This module provides a unified runner and suite of experiments designed to empirically validate or reject the research hypothesis. It allows:
- Running parameterized Federated Learning simulations across multiple rounds.
- Evaluating various combinations of attacks (Label Flipping, Model Replacement, Constrain & Scale, Adaptive Stealth), anomaly detectors (Spectral/Hybrid, Krum, Trimmed Mean), and Proof-of-Sampling policies (Uniform, Risk-Based).
- Aggregating metrics across different rounds.
- Conducting systematic comparisons and ablation studies.

## 2. What mathematical formulation it implements
The evaluation metrics compiled at the end of each round include:
- **Global Model Test Accuracy ($Acc_{global}$)** on clean datasets.
- **Attack Success Rate ($ASR$)**:
  $$ASR = \frac{\sum_{i=1}^{M} \mathbb{I}(\text{Model}(x_{triggered}^{(i)}) = \text{Target Class})}{M}$$
- **False Positive Rate ($FPR$)** on honest updates:
  $$FPR = \frac{FP}{FP + TN}$$
- **True Positive Rate ($TPR$)** on malicious updates:
  $$TPR = \frac{TP}{TP + FN}$$
- **Estimated Verification Cost** under different sampling configurations.
- **Pareto Frontiers** plotting $P_{detect}$ vs. Normalized Verification Cost.

## 3. Based on
- Sun, Ziteng, et al. "Can You Really Backdoor Federated Learning?" arXiv preprint arXiv:1911.07963 (2019).
- Fang, Minghong, et al. "Local Model Poisoning Attacks to Byzantine-Robust Federated Learning." USENIX Security 2020.
- Standard machine learning and detection evaluation metrics (scikit-learn implementations).

## 4. Role
- **Infrastructure** (Provides YAML configuration loaders, comparison orchestrators, ablation suites, and automated result recorders).
