"""Reproducible multi-seed comparison coordinator."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from experiments.comparisons import run_all_comparisons


def run_multiseed_comparisons(base_config: Dict[str, Any], seeds: List[int]) -> pd.DataFrame:
    """Run all comparisons once per seed and save mean/std aggregates.

    Individual seed artifacts are retained below ``results/multiseed``.  The
    consolidated table deliberately reports both mean and sample standard
    deviation, preventing single-run values from being presented as paper
    evidence.
    """
    root = Path(base_config.get("results_dir", "results")) / "multiseed"
    frames: List[pd.DataFrame] = []
    for seed in seeds:
        config = copy.deepcopy(base_config)
        config.update({
            "seed": int(seed),
            "results_dir": str(root / f"seed_{seed}"),
            "plots_dir": str(Path(base_config.get("plots_dir", "plots")) / "multiseed" / f"seed_{seed}"),
        })
        run_all_comparisons(config)
        frame = pd.read_csv(Path(config["results_dir"]) / "summary.csv")
        frame.insert(1, "seed", seed)
        frames.append(frame)

    all_runs = pd.concat(frames, ignore_index=True)
    root.mkdir(parents=True, exist_ok=True)
    all_runs.to_csv(root / "all_seed_results.csv", index=False)

    numeric = [column for column in all_runs.columns if column not in {"configuration", "seed"}]
    mean = all_runs.groupby("configuration", as_index=False)[numeric].mean()
    std = all_runs.groupby("configuration", as_index=False)[numeric].std(ddof=1).fillna(0.0)
    summary = mean[["configuration"]].copy()
    for column in numeric:
        summary[f"{column}_mean"] = mean[column]
        summary[f"{column}_std"] = std[column]
    summary.to_csv(root / "summary_mean_std.csv", index=False)
    (root / "summary_mean_std.json").write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")

    report = ["# Multi-seed benchmark summary", "", f"Seeds: {', '.join(map(str, seeds))}", "", "Values are mean ± sample standard deviation.", ""]
    report.append("| Configuration | Accuracy | ASR | FPR | TPR | Sampling rate |")
    report.append("|---|---:|---:|---:|---:|---:|")
    for _, row in summary.iterrows():
        report.append(
            f"| {row['configuration']} | {row['mean_accuracy_mean']:.4f} ± {row['mean_accuracy_std']:.4f} "
            f"| {row['mean_attack_success_rate_mean']:.4f} ± {row['mean_attack_success_rate_std']:.4f} "
            f"| {row['mean_fpr_mean']:.4f} ± {row['mean_fpr_std']:.4f} "
            f"| {row['mean_tpr_mean']:.4f} ± {row['mean_tpr_std']:.4f} "
            f"| {row['mean_sampling_rate_mean']:.4f} ± {row['mean_sampling_rate_std']:.4f} |"
        )
    (root / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary
