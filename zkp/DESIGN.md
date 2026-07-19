# ZK Verification Layer Design

## 1. Why this module exists
The pluggable Zero-Knowledge Proof (ZKP) module is essential for simulating the computational and communication costs associated with verifying model updates before they are aggregated into the global model. A full cryptographic implementation of ZK-SNARKs or other provers (e.g. GKR, Plonk) for high-dimensional model updates (millions of parameters) on standard CPU environments would render the federated learning benchmark runs prohibitively slow. Therefore, this module provides:
- A pluggable interface that decouple the FL pipeline from specific ZKP libraries.
- A mathematically derived cost model (based on GKR / sumcheck or general SNARK proving times) to simulate execution times and proof sizes.
- A way to evaluate the cost-security tradeoff without waiting hours for cryptographic proofs.

## 2. Mathematical Formulation
To approximate GKR (Goldwasser-Kalai-Rothblum) or sumcheck-based interactive proof protocols for a neural network update verification:
- **Proof Generation Time ($T_{gen}$)**: Scales quasi-linearly with the model parameter dimension $d$ (number of constraints or inputs):
  $$T_{gen}(d) = c_1 \cdot d \log_2(d)$$
- **Proof Verification Time ($T_{ver}$)**: Scales logarithmically with the parameter dimension $d$:
  $$T_{ver}(d) = c_2 \cdot \log_2(d)$$
- **Proof Size ($S_{proof}$)**: Scales logarithmically with the parameter dimension $d$:
  $$S_{proof}(d) = c_3 \cdot \log_2(d) \cdot 32 \text{ bytes}$$

Where $c_1, c_2, c_3$ are scaling constants calibrated from empirical benchmarks of modern interactive provers (e.g., GKR or Libra).

- **Round Cost ($T_{round}$)**:
  $$T_{round} = k \cdot T_{verify\_cost\_per\_client} + N \cdot T_{light\_anomaly\_score}$$
  Where $k$ is the number of sampled clients, $N$ is the total client count, and ZK verification cost per client is $T_{verify} = T_{gen} + T_{ver}$.

## 3. Based on
- Goldwasser, S., Kalai, Y. T., & Rothblum, G. N. "Delegating computation: interactive proofs for PCPs." STOC 2008.
- Xie, T., Zhang, J., Zhang, Y., Papamanthou, C., & Song, D. "Libra: Succinct zero-knowledge proofs with honest prover efficiency." CRYPTO 2019.
- Weng, C., Bhattacharyya, A., & Wang, X. "Mystique: Efficient Zero-Knowledge Proofs for Deep Neural Networks." USENIX Security 2021.

## 4. Role
- **Infrastructure** (Provides the simulator and pluggable abstract interfaces).
