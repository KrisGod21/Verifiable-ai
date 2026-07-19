# Verifiable-AI

**Verifiable-AI** is a mathematically grounded federated learning security benchmark designed to study adversarial model poisoning under non-IID client distributions. It evaluates a hybrid defense pipeline combining:
1. **Non-IID Anomaly Scoring & Outlier Detection** (truncated SVD + covariance-based Mahalanobis distance + Cosine deviation + trust historical updates).
2. **Proof-of-Sampling style Selective Verification** (adaptive risk-based Proof-of-Sampling decision policies).
3. **Proof-policy selective verification** (a benchmark verifier binds accepted updates to a committed model, declared policy, and norm bound; a real ZK backend can replace it).
4. **Hash-chained audit ledger and verifier traceability** for every update decision.

The default verifier is an enforceable benchmark/prototype policy, **not a cryptographic ZK proof**. Results must therefore be described as prototype security-cost measurements until a real prover backend is integrated.

---

## 1. Project Directory Structure

```
Verifiable-AI/
├── data/               # Cache directory for datasets (e.g. MNIST)
├── datasets/           # Non-IID Dirichlet partition logic and loaders
│   ├── loaders.py
│   ├── partition.py
│   └── synthetic.py    # Offline fallback generator
├── models/             # PyTorch Neural Network architectures
│   ├── cnn_mnist.py
│   └── cnn_cifar.py
├── fl/                 # Federated Learning orchestrator
│   ├── client.py
│   └── server.py
├── attacks/            # Backdoor and model poisoning attacks
│   ├── label_flip.py
│   ├── model_replacement.py
│   ├── constrain_scale.py
│   └── adaptive_stealth.py
├── detectors/          # Byzantine detection algorithms
│   ├── spectral.py
│   ├── hybrid.py       # Our proposed multi-signal score
│   ├── krum.py         # Multi-Krum baseline
│   └── trimmed_mean.py # Coordinate-wise trimmed mean baseline
├── sampling/           # Sampling policies for selective ZK verification
│   ├── detection_probability.py
│   ├── pos_scheduler.py
│   └── trust_scores.py
├── zkp/                # Pluggable ZK costs model
│   ├── interface.py    # Strategy pattern verifier interface
│   ├── benchmark_stub.py
│   └── cost_model.py
├── experiments/        # Sweeps, comparisons, configs
│   ├── configs/
│   │   ├── quick.yaml
│   │   └── benchmark.yaml
│   ├── runner.py
│   ├── comparisons.py
│   └── ablations.py
├── results/            # Run summaries and reports (summary.csv, experiment_report.md)
├── plots/              # Saved high-quality plots for research papers
├── utils/              # Seeding, logging, plotting, metrics utilities
├── requirements.txt
├── main.py             # CLI Entrypoint
└── README.md
```

---

## 2. Installation and Requirements

The benchmark requires Python 3.11+. The default dependencies assume CPU execution to facilitate local reproducibility and reviewer convenience. If a GPU/CUDA driver is detected, PyTorch will automatically use it.

```bash
# Clone or navigate to the workspace directory
cd "Verifiable-AI"

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Running the Benchmark

You can execute different simulation modes via the `main.py` entrypoint.

### A. Quick Validation / Debugging Run
Runs a fast FL simulation (10 clients, 5 rounds, MNIST) using the quick configuration profile to ensure the pipeline builds and executes properly:
```bash
python main.py --config experiments/configs/quick.yaml
```

### B. Run the Comparative Analysis
Executes all 8 comparative configurations (baseline, proposed, full verification, robust aggregators) to output a complete summary table and plot curves:
```bash
python main.py --config experiments/configs/quick.yaml --run_comparisons
```
*Outputs will be saved in `results/summary.csv`, `results/summary.json`, `results/experiment_report.md`, and visual plots in `plots/`.*

### C. Run the Ablation Sweeps
Runs sensitivity parameter sweeps (sweeping Dirichlet concentration $\alpha \in \{0.1, 0.5, 1.0\}$, malicious fraction, and sampling rates):
```bash
python main.py --config experiments/configs/quick.yaml --run_ablations
```
*Outputs will be saved in `results/ablations_summary.csv`.*


### D. Run the reproducible three-seed MNIST pilot

This local pilot uses a capped MNIST subset and one FL round. It verifies the full artifact pipeline and reports mean/std; it is not a final paper experiment.

```bash
python main.py --config experiments/configs/mnist_pilot.yaml --seeds 42,43,44
```

Outputs include `results/multiseed/all_seed_results.csv`, `summary_mean_std.csv`, a Markdown report, per-run audit ledgers, and `results/verifier_traceability.csv`.

## 4. Proof policy and audit boundary

For sampled updates, the benchmark verifier tests this policy statement:

> The update was produced by the approved local-training procedure from the committed global model, under declared hyperparameters, and satisfies the update-norm bound.

An invalid sampled proof is excluded before FedAvg. Unsampled updates remain eligible unless the detector flags them; this is the explicit Proof-of-Sampling cost-security tradeoff. The current `procedure_attested` input is benchmark ground truth, not a deployable signal. A real prover must cryptographically establish the same statement without trusting that input.

Each update decision is written to a SHA-256 hash-chained local ledger. This supplies tamper-evident prototype auditability, not distributed blockchain consensus.

---

## 5. How to Plug in a Real ZKP Backend

This benchmark decouples the federated loop orchestration from cryptographic provers using the **Strategy Pattern** via [zkp/interface.py](file:///c:/Users/Mamta%20Sharma/Downloads/Research%20paper/Verifiable-AI/zkp/interface.py).

To integrate a real prover (e.g., EZKL, Plonk, SP1):
1. Inherit from `ZKVerifierInterface` in a new file (e.g., `zkp/ezkl_backend.py`):
   ```python
   from zkp.interface import ZKVerifierInterface, Proof

   class EZKLVerifier(ZKVerifierInterface):
       def generate_proof(self, client_update, model_params, **kwargs):
           # 1. Compile model update verification to circuit
           # 2. Call ezkl.prove() to generate proof
           # 3. Measure verification time
           return Proof(
               proof_bytes=raw_proof_bytes,
               public_inputs=public_inputs,
               gen_time=actual_gen_time,
               size_bytes=len(raw_proof_bytes),
               prover_name="EZKL_Halo2"
           )

       def verify_proof(self, proof):
           # Call ezkl.verify()
           return True
   ```
2. Instantiate `EZKLVerifier` instead of `BenchmarkZKStub` in `experiments/runner.py` or through the server configuration setup.
3. No other modules in the system (orchestration, aggregation, metrics) need to be rewritten.
