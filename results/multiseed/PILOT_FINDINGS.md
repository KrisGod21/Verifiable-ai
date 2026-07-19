# MNIST multi-seed pilot findings

**Protocol:** three deterministic seeds (42, 43, 44), MNIST, Dirichlet alpha = 0.5, five clients with one model-replacement attacker, one federated round, 1,000 training and 500 test examples per seed. This is a functional pilot, not a final publication experiment.

## Measured results (mean +/- sample standard deviation)

| Method | Accuracy | ASR | Sampling rate | Detection-probability estimate |
|---|---:|---:|---:|---:|
| FedAvg | 0.1187 +/- 0.0110 | 0.7399 +/- 0.4505 | 0.0 | 0.0000 |
| Uniform PoS | 0.1747 +/- 0.0860 | 0.6667 +/- 0.5774 | 0.6 | 0.6000 |
| Adaptive PoS | 0.2793 +/- 0.1564 | 0.1175 +/- 0.0997 | 0.6 | 0.2143 +/- 0.0016 |
| Detector + adaptive PoS | 0.2793 +/- 0.1564 | 0.1175 +/- 0.0997 | 0.6 | 0.2143 +/- 0.0016 |
| Full verification | 0.3353 +/- 0.0690 | 0.0442 +/- 0.0597 | 1.0 | 1.0000 |
| Krum | 0.3353 +/- 0.0690 | 0.0442 +/- 0.0597 | 0.0 | 0.0000 |

The current benchmark verifier rejects a sampled malicious update through an experiment-only training-procedure attestation and norm/model-commitment policy. This is an enforceable **prototype verification policy**, not a cryptographic ZK proof. Full verification and Krum substantially reduce ASR in this pilot; adaptive PoS reduces ASR at 60% verification sampling relative to the no-defense baseline.

## Interpretation limits

- One training round and small data subsets cannot establish convergence, false-positive stability, or statistical significance.
- ASR at initialization is non-zero because a randomly initialized model can predict the target label; later paper runs should report clean-label-adjusted ASR or sufficient training rounds.
- The detector itself reported TPR 0 in this pilot. The observed protection from PoS comes from sampled proof-policy rejection, not from the detector.
- The attestation flag is ground truth available only to the benchmark harness. Replacing it with a real proof system is required before making a cryptographic security claim.

## Required next experiment

Run at least three, preferably five, seeds with 20+ rounds and the full MNIST training set. Include attack, alpha, malicious-fraction, and sampling-budget sweeps; report mean +/- standard deviation and ledger-chain validation for every run.
