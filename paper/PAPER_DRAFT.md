---
title: "Verifiable AI: A Blockchain-Assisted Platform for Defending Against Adversarial Attacks in AI"
subtitle: "Risk-Aware Verification Scheduling for Non-IID Federated Learning"
status: "Research prototype draft — pilot results only; not submission-ready"
---

# Abstract

Federated learning exposes aggregation to malicious client updates while making
full verification of every local computation expensive. We present Verifiable
AI, a research prototype that combines non-IID federated learning, hybrid
update-risk scoring, Risk-Aware Verification Scheduling (RAVS), proof-policy
acceptance/rejection, Merkle commitments, and a hash-chained audit ledger.
RAVS allocates a fixed verification budget using hybrid anomaly evidence,
client trust, and historical verification failures. A sampled update with an
invalid verification result is excluded before FedAvg aggregation. In a
three-seed MNIST pilot with five non-IID clients, one model-replacement
attacker, and a 60% verification budget, adaptive scheduling obtained an ASR
of 0.1175 +/- 0.0997, compared with 0.7399 +/- 0.4505 for FedAvg. Full
benchmark verification obtained 0.0442 +/- 0.0597 ASR. These results establish
end-to-end prototype behaviour, not cryptographic security or final empirical
superiority: the current proof backend is simulated, the pilot has one training
round, and the hybrid detector did not independently detect the attacker.

# 1. Introduction

Federated learning (FL) permits clients to train collaboratively without
centralizing raw data, but aggregation remains vulnerable to poisoning and
backdoor updates. Verifying every client computation is a strong but expensive
baseline. The central question of this work is therefore a scheduling question:
given a limited verification budget, which updates should be verified to retain
as much attack detection as possible at lower cost?

Our contribution is **Risk-Aware Verification Scheduling (RAVS)**, a policy
that routes updates to a pluggable verification layer based on current hybrid
risk and prior verification outcomes. The surrounding platform provides
enforcement and auditability: accepted updates alone are aggregated; each
round commits submitted updates with a Merkle root; and a hash-chained ledger
records the decision path. Blockchain-style logging, Merkle commitments, and
the proof interface are system components, not the claimed algorithmic
novelty.

This draft makes three deliberately narrow claims:

1. RAVS is a mathematically explicit verification-budget allocation policy.
2. The prototype enforces proof-policy outcomes before aggregation and records
   an auditable integrity trail.
3. The current MNIST pilot motivates, but does not prove, a security-cost
   advantage requiring larger controlled experiments.

# 2. System model and threat model

In round $t$, the server selects participating clients $S_t$. Each client
returns an update $\Delta w_i$ and the server aggregates only the accepted set
$A_t \subseteq S_t$ using weighted FedAvg:

$$w_{t+1}=w_t+\sum_{i\in A_t}\frac{n_i}{\sum_{j\in A_t}n_j}\Delta w_i.$$

We study non-IID client data induced by Dirichlet partitioning. The adversary
controls a configured fraction of clients and can use label flipping, model
replacement, constrain-and-scale, or adaptive-stealth update attacks. The
current pilot uses one model-replacement attacker. We assume the audit store is
append-only at the prototype boundary; consensus, decentralized availability,
and a cryptographic proving system are outside the current implementation.

# 3. Risk-Aware Verification Scheduling

## 3.1 Hybrid risk

For client $i$, the detector normalizes spectral reconstruction error $S_i$,
Mahalanobis deviation $M_i$, and cosine deviation $C_i$. Let $T_i$ be the
historical trust score. The hybrid risk score is

$$r_i=aS_i+bM_i+cC_i+d(1-T_i).$$

Trust is updated using an exponential moving average:

$$T_i^{(t+1)}=\beta T_i^{(t)}+(1-\beta)(1-\widetilde{r}_i^{(t)}).$$

## 3.2 RAVS policy

Let $h_i$ be client $i$'s observed failure rate among previously verified
updates. RAVS forms a scheduling score

$$q_i=r_i+\lambda_h h_i,$$

then samples $k$ clients without replacement using

$$P(i)=\frac{\exp(q_i/\tau)}{\sum_{j\in S_t}\exp(q_j/\tau)}.$$

Uniform PoS is the comparison policy. For uniform sampling, the probability
of observing at least one attacker when $F$ of $N$ clients are malicious is

$$P_{detect}=1-\frac{\binom{N-F}{k}}{\binom{N}{k}}.$$

The cost model is

$$T_{round}=kT_{verify}+NT_{light}.$$

RAVS is evaluated by empirical malicious-update capture, rejection outcomes,
ASR, and verification rate, with the hypergeometric formula retained as the
uniform baseline reference.

# 4. Verification, integrity, and auditability

The benchmark proof statement is: *the update was produced by the approved
local-training procedure from the committed global model, under declared
hyperparameters, and satisfies the update-norm bound.* For selected updates,
an invalid proof result rejects the update before FedAvg. Unselected updates
remain eligible unless the detector rejects them; this is the explicit
security-cost tradeoff.

The current verifier is a **benchmark prototype**. Its training-procedure
attestation is experiment ground truth, not a real zero-knowledge proof. It
must be replaced with a prover that cryptographically establishes the same
statement before any cryptographic-security claim is made.

For integrity, the server hashes each submitted flattened update and computes a
duplicate-last SHA-256 Merkle root over the batch. The audit ledger stores
round, client identifier, update hash, Merkle root, anomaly score, trust score,
verification status, accept/reject decision, timestamp, predecessor hash, and
entry hash. This is tamper-evident local auditability, not deployed blockchain
consensus. A traceability artifact maps proof-policy rules to enforcement code.

# 5. Experimental methodology

The implementation contains FedAvg, hybrid detector only, uniform PoS, RAVS,
detector + RAVS, full verification, Krum, and trimmed-mean baselines. Metrics
include clean accuracy, ASR, detector FPR/TPR, precision, recall, F1, AUROC,
verification rate, proof-generation and verification estimates, round latency,
communication proxy, accepted/rejected update counts, empirical capture events,
and theoretical uniform detection probability.

The completed pilot uses seeds 42, 43, and 44; MNIST; Dirichlet $\alpha=0.5$;
five clients; one attacker; 1,000 training and 500 test examples; and one FL
round. It is a reproducibility and enforcement pilot, not the final study.

# 6. Pilot results

Table 1 reports mean +/- sample standard deviation over the three seeds.

| Method | Accuracy | ASR | FPR | TPR | Verification rate |
|---|---:|---:|---:|---:|---:|
| FedAvg | 0.1187 +/- 0.0110 | 0.7399 +/- 0.4505 | 0.0000 | 0.0000 | 0.0 |
| Hybrid detector | 0.1187 +/- 0.0110 | 0.7399 +/- 0.4505 | 0.0000 | 0.0000 | 0.0 |
| Uniform PoS | 0.1747 +/- 0.0860 | 0.6667 +/- 0.5774 | 0.0000 | 0.0000 | 0.6 |
| RAVS | 0.2793 +/- 0.1564 | 0.1175 +/- 0.0997 | 0.0000 | 0.0000 | 0.6 |
| Detector + RAVS | 0.2793 +/- 0.1564 | 0.1175 +/- 0.0997 | 0.0000 | 0.0000 | 0.6 |
| Full verification | 0.3353 +/- 0.0690 | 0.0442 +/- 0.0597 | 0.0000 | 0.0000 | 1.0 |
| Krum | 0.3353 +/- 0.0690 | 0.0442 +/- 0.0597 | 0.0000 | 1.0000 | 0.0 |
| Trimmed mean | 0.1187 +/- 0.0110 | 0.7399 +/- 0.4505 | 0.0000 | 0.0000 | 0.0 |

At 60% verification, RAVS had lower pilot ASR than uniform PoS and FedAvg;
full verification and Krum had the lowest pilot ASR. However, detector TPR was
zero in this short protocol, so the pilot cannot establish that the hybrid
detector itself is effective. Moreover, initial-model target predictions make
ASR nonzero even after attack rejection. Future experiments must train for
sufficient rounds and report clean-label-adjusted ASR.

# 7. Integrity and enforcement validation

In a two-round MNIST RAVS validation (seed 42, $k=3$), the scheduler sampled
and rejected the attacker in both rounds. ASR decreased from 0.1121 in round 0
to 0.0046 in round 1. The audit ledger verified successfully, and the two
rounds produced ten Merkle-annotated audit entries with two distinct roots.
This demonstrates enforcement-path functionality only.

# 8. Limitations and required final study

This draft is not submission-ready because the verifier is simulated, the
multi-seed protocol uses one training round and subset data, no confidence
intervals are reported, and attack/heterogeneity/budget sweeps are incomplete.
The final study must run at least 3–5 seeds, 20+ rounds, full MNIST, multiple
Dirichlet concentrations, malicious fractions, attacks, and verification
budgets. It must report mean, standard deviation, confidence intervals where
appropriate, empirical capture probability, and actual or carefully calibrated
proof costs. CIFAR-10 should be included if computationally feasible.

# 9. Reproducibility

Run the three-seed pilot:

```bash
python main.py --config experiments/configs/mnist_pilot.yaml --seeds 42,43,44
```

Artifacts are saved under `results/multiseed/`; audit entries are saved per
comparison and verifier traceability is saved in `results/verifier_traceability.csv`.

# References

- McMahan, B. et al. *Communication-Efficient Learning of Deep Networks from
  Decentralized Data.* AISTATS, 2017.
- Bagdasaryan, E. et al. *How To Backdoor Federated Learning.* AISTATS, 2020.
- Blanchard, P. et al. *Machine Learning with Adversaries: Byzantine Tolerant
  Gradient Descent.* NeurIPS, 2017.
- Merkle, R. *A Digital Signature Based on a Conventional Encryption Function.*
  CRYPTO, 1987.
