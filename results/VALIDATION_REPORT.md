# Verifiable-AI Validation Findings

**Status: implementation smoke test passed; not publication-ready.**

## Executed protocol

- Date: 2026-07-19
- Dataset: synthetic cluster fallback
- Clients: 5, including 1 malicious client (20%)
- Rounds: 1; random seed: 42
- Partition: Dirichlet alpha = 0.5
- Attack: model replacement with a triggered local training set
- Verification budget: 3 of 5 client updates for PoS variants

The run completed all eight configured comparisons and saved per-round CSV,
JSONL, JSON summaries, and generated plots.  `summary.csv` is the source for
the values below.

| Configuration | Clean accuracy | ASR | Detector TPR/FPR | Sampling rate | Detection-probability estimate |
|---|---:|---:|---:|---:|---:|
| FedAvg baseline | 0.092 | 1.000 | 0.000 / 0.000 | 0.0 | 0.000 |
| Hybrid detector | 0.092 | 1.000 | 0.000 / 0.000 | 0.0 | 0.000 |
| Uniform PoS | 0.092 | 1.000 | 0.000 / 0.000 | 0.6 | 0.600 |
| Adaptive PoS | 0.092 | 1.000 | 0.000 / 0.000 | 0.6 | 0.213 |
| Detector + adaptive PoS | 0.092 | 1.000 | 0.000 / 0.000 | 0.6 | 0.213 |
| Full ZKP stub | 0.092 | 1.000 | 0.000 / 0.000 | 1.0 | 1.000 |
| Krum | 0.311 | 0.000 | 1.000 / 0.000 | 0.0 | 0.000 |
| Trimmed mean | 0.092 | 1.000 | 0.000 / 0.000 | 0.0 | 0.000 |

## Evidence-based findings

1. The repaired run produces real, non-zero metrics. The former all-zero
   comparison table was an artifact of an empty round-history bug and must not
   be used.
2. In this smoke test, Krum is the only evaluated aggregation defense that
   suppresses the attack (ASR 0.000). The proposed detector + adaptive PoS
   configuration does **not** suppress it (ASR 1.000).
3. Adaptive PoS has a lower reported detection-probability estimate than
   uniform PoS at the same sampling rate (0.213 versus 0.600). This does not
   support the claimed adaptive-sampling advantage.
4. Full ZKP has ASR 1.000 despite sampling every client. The current ZK layer
   is a cost-only stub: it always accepts a proof, and its outcome is not used
   to exclude an update from aggregation. It is not evidence of cryptographic
   protection against model poisoning.

## Publication decision

Do **not** make claims that the proposed PoS/ZKP defense improves security,
reduces attack success, or dominates uniform sampling from these results. The
protocol has one seed and one round, uses a synthetic fallback dataset, and
does not estimate uncertainty. The plots are diagnostic artifacts, not paper
figures.

Before submission, the implementation needs an explicitly specified proof
statement and a verified-proof acceptance/rejection policy connected to server
aggregation. Then run pre-registered comparisons across multiple seeds,
longer convergence horizons, MNIST/CIFAR-10, non-IID levels, attacks, and
verification budgets; report mean, standard deviation or confidence intervals,
and exact hardware/runtime details.
