# RAVS implementation and validation report

## Implemented system changes

- **Risk-Aware Verification Scheduler (RAVS):** uses hybrid risk plus the
  historical verification-failure rate, then samples without replacement
  according to softmax probabilities under a fixed budget.
- **Proof-policy aggregation gate:** a sampled update is excluded from FedAvg
  when its benchmark verification result is invalid.
- **Merkle integrity:** every round computes a SHA-256 Merkle root over all
  submitted update commitments; the root is stored with each audit decision.
- **Audit ledger:** decisions are stored in a hash-chained append-only JSONL
  ledger. Existing traceability metadata maps each policy rule to enforcement
  code.

## Two-round MNIST RAVS validation

Configuration: seed 42, MNIST pilot subset (1,000 train / 500 test), five
non-IID clients, one model-replacement attacker, alpha = 0.5, verification
budget k = 3.

| Round | Clean accuracy | ASR | Sampled malicious | Proof-rejected malicious | Accepted / rejected |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.4100 | 0.1121 | 1 | 1 | 4 / 1 |
| 1 | 0.3840 | 0.0046 | 1 | 1 | 4 / 1 |

The ledger chain verified successfully. The new two rounds produced ten Merkle
annotated audit entries, two distinct round roots, and two rejected entries.

## Scope boundary

The verifier is a benchmark prototype: its training-procedure attestation is
controlled experiment ground truth, not a cryptographic proof. Therefore this
result establishes end-to-end enforcement and a measured scheduler tradeoff,
but does not establish cryptographic security. The prior three-seed MNIST
pilot remains the only multi-seed result; a paper submission still requires
full-scale multi-round, multi-attack sweeps and a real prover backend or a
strictly prototype-scoped claim.
