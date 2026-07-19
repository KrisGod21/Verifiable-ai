"""
utils/plotting.py
=================
Infrastructure module: Publication-quality plot generation.

Purpose
-------
All visualisations for the paper are generated here. Every function
saves a PNG at 300 DPI (suitable for IEEE/ACM publication).

Plots generated
---------------
1. Accuracy vs rounds (multiple experiment lines)
2. Attack Success Rate vs rounds
3. False Positive Rate vs rounds (critical for non-IID paper)
4. ROC curve (detector)
5. Score distributions: honest vs malicious clients
6. Proof cost vs number of sampled clients (k)
7. Verification cost vs sampling rate
8. Client trust score evolution over rounds
9. Non-IID class distribution heatmap (Dirichlet partition)
10. Security-cost Pareto frontier

Design
------
All functions are stateless. They receive data and a save path.
Style: seaborn-v0_8-whitegrid, custom colour palette (not default matplotlib).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for headless servers)
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

# ─── Global style ────────────────────────────────────────────────────────────
PALETTE = sns.color_palette("tab10")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
DPI = 300


def _save(fig: plt.Figure, path: Path) -> None:
    """Save figure and close it to free memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_vs_rounds(
    results: Dict[str, List[float]],
    save_path: Path,
    title: str = "Global Model Accuracy vs. FL Rounds",
) -> None:
    """
    Line plot: accuracy per round, one line per experiment configuration.

    Parameters
    ----------
    results : dict
        Keys are experiment labels, values are lists of accuracy per round.
    save_path : Path
        Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, acc_list) in enumerate(results.items()):
        rounds = list(range(1, len(acc_list) + 1))
        ax.plot(rounds, acc_list, label=label, color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1.05)
    _save(fig, save_path)


def plot_asr_vs_rounds(
    results: Dict[str, List[float]],
    save_path: Path,
    title: str = "Attack Success Rate vs. FL Rounds",
) -> None:
    """
    Line plot: Attack Success Rate (ASR) per round.
    Lower ASR = better defense.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, asr_list) in enumerate(results.items()):
        rounds = list(range(1, len(asr_list) + 1))
        ax.plot(rounds, asr_list, label=label, color=PALETTE[i % len(PALETTE)],
                linewidth=2, linestyle="--" if "baseline" in label.lower() else "-")
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Attack Success Rate")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="red", linestyle=":", alpha=0.5, label="50% ASR")
    _save(fig, save_path)


def plot_fpr_vs_rounds(
    results: Dict[str, List[float]],
    save_path: Path,
    title: str = "False Positive Rate on Honest Clients vs. FL Rounds",
) -> None:
    """
    Line plot: FPR on honest clients per round.

    This is the central plot for the paper's non-IID claim:
    under strong non-IID (low alpha), FPR is elevated even for
    honest clients because their updates look anomalous.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, fpr_list) in enumerate(results.items()):
        rounds = list(range(1, len(fpr_list) + 1))
        ax.plot(rounds, fpr_list, label=label, color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("False Positive Rate (Honest Clients)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1.05)
    _save(fig, save_path)


def plot_roc_curve(
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Path,
    title: str = "Detector ROC Curve",
) -> None:
    """
    ROC curve for one or multiple detector configurations.

    Parameters
    ----------
    roc_data : dict
        Keys = label strings, values = (fpr_arr, tpr_arr) tuples.
    save_path : Path
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.5)")
    for i, (label, (fpr_arr, tpr_arr)) in enumerate(roc_data.items()):
        auc = np.trapz(tpr_arr, fpr_arr)
        ax.plot(fpr_arr, tpr_arr, label=f"{label} (AUC={auc:.3f})",
                color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, save_path)


def plot_score_distributions(
    honest_scores: np.ndarray,
    malicious_scores: np.ndarray,
    threshold: float,
    save_path: Path,
    title: str = "Hybrid Risk Score Distributions: Honest vs. Malicious",
) -> None:
    """
    KDE + histogram plot comparing anomaly score distributions.

    This plot directly supports the paper claim: under non-IID,
    honest client score distributions overlap with malicious distributions,
    explaining elevated FPR.

    Parameters
    ----------
    honest_scores : np.ndarray
        Hybrid risk scores of honest clients.
    malicious_scores : np.ndarray
        Hybrid risk scores of malicious clients.
    threshold : float
        Detection threshold line.
    save_path : Path
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(honest_scores) > 0:
        sns.kdeplot(honest_scores, ax=ax, fill=True, alpha=0.4,
                    label="Honest clients", color=PALETTE[0])
    if len(malicious_scores) > 0:
        sns.kdeplot(malicious_scores, ax=ax, fill=True, alpha=0.4,
                    label="Malicious clients", color=PALETTE[1])
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Hybrid Risk Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=9)
    _save(fig, save_path)


def plot_proof_cost_vs_k(
    k_values: List[int],
    cost_values: List[float],
    save_path: Path,
    title: str = "Total Verification Cost vs. Number of Sampled Clients (k)",
) -> None:
    """
    Line plot: total ZKP cost (simulated) vs. k (clients verified per round).

    Supports the paper claim that PoS + ZKP is cheaper than full ZKP.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, cost_values, "o-", color=PALETTE[2], linewidth=2, markersize=5)
    ax.set_xlabel("Number of Clients Selected for ZK Verification (k)")
    ax.set_ylabel("Total Verification Cost (simulated seconds)")
    ax.set_title(title)
    _save(fig, save_path)


def plot_verification_cost_vs_sampling_rate(
    sampling_rates: List[float],
    full_zkp_costs: List[float],
    pos_zkp_costs: List[float],
    save_path: Path,
    title: str = "Verification Cost vs. Sampling Rate",
) -> None:
    """
    Comparison: Full ZKP every round vs. PoS + ZKP for sampled clients only.

    Parameters
    ----------
    sampling_rates : list of float
        k/N values from 0 to 1.
    full_zkp_costs : list of float
        Cost of full ZKP at each sampling rate (constant).
    pos_zkp_costs : list of float
        Cost of PoS+ZKP at each sampling rate.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sampling_rates, full_zkp_costs, "r--", linewidth=2, label="Full ZKP every round")
    ax.plot(sampling_rates, pos_zkp_costs, "b-", linewidth=2, label="PoS + ZKP (sampled)")
    ax.fill_between(sampling_rates, pos_zkp_costs, full_zkp_costs,
                    alpha=0.15, color="green", label="Cost reduction")
    ax.set_xlabel("Sampling Rate (k / N)")
    ax.set_ylabel("Simulated Round Latency (s)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    _save(fig, save_path)


def plot_trust_evolution(
    trust_history: Dict[int, List[float]],
    malicious_ids: List[int],
    save_path: Path,
    title: str = "Client Trust Score Evolution Over Rounds",
) -> None:
    """
    Multi-line plot: trust score per client over FL rounds.

    Honest clients should maintain high trust; malicious clients' trust
    should decay as they get flagged repeatedly.

    Parameters
    ----------
    trust_history : dict
        Keys = client IDs, values = list of trust scores per round.
    malicious_ids : list of int
        IDs of malicious clients (plotted differently).
    save_path : Path
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for cid, scores in trust_history.items():
        is_mal = cid in malicious_ids
        ax.plot(
            list(range(1, len(scores) + 1)),
            scores,
            color="red" if is_mal else "steelblue",
            alpha=0.6 if not is_mal else 0.9,
            linewidth=1.5 if is_mal else 0.8,
            linestyle="-" if not is_mal else "--",
        )
    # Legend proxies
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="steelblue", linewidth=1.5, label="Honest clients"),
        Line2D([0], [0], color="red", linestyle="--", linewidth=1.5, label="Malicious clients"),
    ]
    ax.legend(handles=handles, fontsize=9)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Trust Score")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    _save(fig, save_path)


def plot_noniid_heatmap(
    client_class_counts: np.ndarray,
    save_path: Path,
    title: str = "Non-IID Client Data Distribution (Dirichlet Partition)",
) -> None:
    """
    Heatmap: rows = clients, columns = classes, cells = sample count.

    Visually demonstrates the non-IID nature of Dirichlet partitioning.
    Low alpha → strong heterogeneity → brighter single cells per row.

    Parameters
    ----------
    client_class_counts : np.ndarray, shape (num_clients, num_classes)
        Number of samples per (client, class) pair.
    save_path : Path
    """
    n_clients, n_classes = client_class_counts.shape
    fig_height = max(4, n_clients * 0.25)
    fig, ax = plt.subplots(figsize=(8, fig_height))

    # Normalise rows so each client's distribution sums to 1
    row_sums = client_class_counts.sum(axis=1, keepdims=True)
    dist = np.where(row_sums > 0, client_class_counts / row_sums, 0.0)

    sns.heatmap(
        dist,
        ax=ax,
        cmap="Blues",
        xticklabels=[f"C{c}" for c in range(n_classes)],
        yticklabels=[f"Client {i}" for i in range(n_clients)] if n_clients <= 30 else False,
        linewidths=0.3,
        linecolor="gray",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Proportion of class samples"},
    )
    ax.set_xlabel("Class")
    ax.set_ylabel("Client")
    ax.set_title(title)
    _save(fig, save_path)


def plot_security_cost_pareto(
    experiment_labels: List[str],
    detection_rates: List[float],
    verification_costs: List[float],
    save_path: Path,
    title: str = "Security–Cost Pareto Frontier",
) -> None:
    """
    Scatter plot: detection rate (y) vs verification cost (x).

    The ideal operating point is top-left: high detection, low cost.
    This plot is the key figure for the paper's main claim.

    Parameters
    ----------
    experiment_labels : list of str
        Label for each experiment point.
    detection_rates : list of float
        P_detect estimate for each experiment.
    verification_costs : list of float
        Normalised verification cost for each experiment.
    save_path : Path
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (label, dr, vc) in enumerate(zip(experiment_labels, detection_rates, verification_costs)):
        ax.scatter(vc, dr, color=PALETTE[i % len(PALETTE)], s=80, zorder=5)
        ax.annotate(label, (vc, dr), textcoords="offset points",
                    xytext=(6, 3), fontsize=8)
    ax.set_xlabel("Normalised Verification Cost (lower = better)")
    ax.set_ylabel("Estimated Detection Probability")
    ax.set_title(title)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)
    ax.annotate("← Ideal region", xy=(0.05, 0.95), fontsize=9,
                color="green", style="italic")
    _save(fig, save_path)
