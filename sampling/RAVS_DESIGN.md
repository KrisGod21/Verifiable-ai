# Risk-Aware Verification Scheduling (RAVS)

RAVS is the proposed scheduling algorithm. Given fixed budget `k`, it ranks
updates by the hybrid detector risk and prior verification failures:

`q_i = RiskScore_i + lambda_h * failure_rate_i`

`P(i) = exp(q_i / tau) / sum_j exp(q_j / tau)`

The hybrid score is `RiskScore_i = a*S_i + b*M_i + c*C_i + d*(1-Trust_i)`.
Sampling is without replacement. Controlled experiments record whether a
malicious update was sampled, alongside the hypergeometric uniform baseline.
Proof outcomes update history for later rounds.

RAVS is the algorithmic contribution. Merkle commitments, the audit ledger,
and the pluggable proof interface provide integrity and auditability rather
than algorithmic novelty.
