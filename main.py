"""
main.py
=======
Research Prototype CLI Entrypoint.

Purpose
-------
Parses configuration parameters and triggers single experimental runs,
comparison suites, or ablation studies. All configuration items can be
loaded from a YAML file and overridden dynamically via CLI arguments.
"""

import argparse
import yaml
import sys
from pathlib import Path
from typing import Dict, Any

from utils.logging_utils import get_logger
from experiments.runner import ExperimentRunner
from experiments.comparisons import run_all_comparisons
from experiments.ablations import run_ablation_suite
from experiments.multiseed import run_multiseed_comparisons
from traceability.analyzer import build_traceability

logger = get_logger("Main")


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Verifiable-AI: Federated Learning Security and ZK Verification Cost Benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/configs/quick.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--run_comparisons",
        action="store_true",
        help="Run all 8 baseline and proposed defense comparison configurations.",
    )
    parser.add_argument(
        "--run_ablations",
        action="store_true",
        help="Run sensitivity ablation studies (sweeping alpha, malicious fractions, sample size k).",
    )
    parser.add_argument(
        "--seeds", type=str,
        help="Comma-separated seeds; runs the full comparison suite per seed and aggregates mean/std.",
    )
    # CLI Overrides for convenience
    parser.add_argument(
        "--dataset", type=str, help="Override dataset name (mnist, cifar10, synthetic)."
    )
    parser.add_argument(
        "--num_rounds", type=int, help="Override number of FL rounds."
    )
    parser.add_argument(
        "--num_clients", type=int, help="Override total number of clients N."
    )
    parser.add_argument(
        "--alpha", type=float, help="Override Dirichlet partitioning alpha parameter."
    )
    parser.add_argument(
        "--attack_type", type=str, help="Override attack type (label_flip, model_replacement, etc.)."
    )
    parser.add_argument(
        "--sampling_policy", type=str, help="Override PoS policy."
    )
    parser.add_argument(
        "--pos_k", type=int, help="Override sample size k."
    )

    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load yaml configuration file.
    """
    path = Path(config_path)
    if not path.exists():
        logger.error(f"Configuration file not found: {path.absolute()}")
        sys.exit(1)

    with open(path, "r") as f:
        try:
            return yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            logger.error(f"Error parsing YAML file: {exc}")
            sys.exit(1)


def main() -> None:
    args = parse_args()
    
    # Load yaml configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.dataset:
        config["dataset"] = args.dataset
    if args.num_rounds:
        config["num_rounds"] = args.num_rounds
    if args.num_clients:
        config["num_clients"] = args.num_clients
    if args.alpha is not None:
        config["alpha"] = args.alpha
    if args.attack_type:
        config["attack_type"] = args.attack_type
    if args.sampling_policy:
        config["sampling_policy"] = args.sampling_policy
    if args.pos_k:
        config["pos_k"] = args.pos_k

    logger.info("Configuration parameters successfully loaded and verified:")
    for k, v in config.items():
        logger.info(f"  {k}: {v}")

    # Always emit an auditable map from the implemented verifier rules to the
    # policy metadata used by the benchmark.
    results_dir = Path(config.get("results_dir", "results"))
    build_traceability(Path("traceability/verifier_policy.json"), results_dir / "verifier_traceability.csv")

    # Run requested mode
    if args.seeds:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        if not seeds:
            parser.error("--seeds requires at least one integer")
        logger.info(f"Executing multi-seed comparison suite for seeds: {seeds}")
        run_multiseed_comparisons(config, seeds)
    elif args.run_comparisons:
        logger.info("Executing full comparisons suite...")
        run_all_comparisons(config)
    elif args.run_ablations:
        logger.info("Executing ablation studies suite...")
        run_ablation_suite(config)
    else:
        logger.info("Executing single experiment run configuration...")
        runner = ExperimentRunner(config, experiment_name="single_run")
        runner.run()


if __name__ == "__main__":
    main()
