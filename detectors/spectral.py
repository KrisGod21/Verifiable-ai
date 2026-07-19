"""
detectors/spectral.py
=====================
Component: Spectral / SVD / Covariance Anomaly Scores.

Purpose
-------
Computes three individual anomaly signals that are later combined by the
HybridDetector. This module is NOT a standalone detector — it is a
feature extractor producing three scores per client:
  1. Spectral score (SVD reconstruction error)
  2. Mahalanobis distance score
  3. Cosine deviation from the honest mean

Each score captures a different aspect of how anomalous a client update is.
Combining them (in hybrid.py) makes the detector more robust than any
single signal, especially under non-IID data.

Mathematical Formulation
------------------------

Setup:
    G ∈ ℝ^{n×d}   — matrix of n client updates, each of dim d
    X = G - mean(G, axis=0)   — centred updates

1. Spectral score (SVD reconstruction error):
    [U, S, Vᵀ] = SVD(X)          (full or truncated)
    V_r = Vᵀ[:r, :]              (top-r right singular vectors, shape r×d)
    x̂_i = V_r^T (V_r x_i)       (projection and reconstruction)
    spectral_score_i = ||x_i - x̂_i||²_2

    Interpretation: Updates that lie far from the principal subspace of the
    update matrix are anomalous. Malicious updates often create a distinct
    direction in the SVD that honest updates do not span.

2. Mahalanobis distance score:
    C = X^T X / n                (sample covariance, shape d×d)
    C⁺ = pseudo-inverse of C     (use SVD truncation for stability)
    mahal_i = x_i^T C⁺ x_i      (squared Mahalanobis distance)

    For high-dimensional d, we compute the pseudo-inverse in the
    reduced SVD space (top-r components) to avoid numerical issues.

    Interpretation: Mahalanobis accounts for correlations between parameters.
    An update with unusual covariance structure scores high even if its
    L2 norm is within the normal range.

3. Cosine deviation from honest mean:
    μ = mean(G, axis=0)          (mean update across all clients)
    cos_sim_i = (g_i · μ) / (||g_i|| · ||μ||)
    cosine_score_i = 1 - cos_sim_i

    Interpretation: The direction of a client's update matters.
    A malicious client pulling the model away from the honest gradient
    direction shows high cosine deviation.

Non-IID Challenge (Paper Claim)
--------------------------------
Under strong non-IID (low α), honest client updates naturally span very
different directions (because they see different class distributions).
This means:
  - The spectral reconstruction error is HIGH even for honest clients
  - The Mahalanobis distance is HIGH even for honest clients
  - The cosine deviation is HIGH even for honest clients

This causes elevated FPR for ANY detector. Our paper quantifies this
as a function of α and attack type.

Role: Our Contribution (component of hybrid detector)
Based on: Blanchard et al. "Byzantine-Tolerant Machine Learning." 2017.
          Fung et al. "Mitigating Sybils in Federated Learning Poisoning."
          NDSS 2018 (FoolsGold, cosine similarity insight).
"""

from typing import List, Tuple
import numpy as np


def compute_spectral_scores(
    updates_matrix: np.ndarray,
    n_components: int = 5,
) -> np.ndarray:
    """
    Compute SVD reconstruction error scores for each client update.

    Parameters
    ----------
    updates_matrix : np.ndarray, shape (n_clients, d)
        Centred client updates (X = G - mean(G)).
        Pass the raw updates; centring is done internally.
    n_components : int
        Number of top principal components to use for reconstruction.
        Higher → captures more variance → lower scores overall.
        Recommended: 5–10 for MNIST (d ≈ 93K), adjust for CIFAR-10.

    Returns
    -------
    np.ndarray, shape (n_clients,)
        Spectral anomaly scores (higher = more anomalous).
    """
    n, d = updates_matrix.shape
    if n < 2:
        return np.zeros(n)

    # Centre the update matrix
    mean_update = updates_matrix.mean(axis=0)  # shape: (d,)
    X = updates_matrix - mean_update           # shape: (n, d)

    # Truncated SVD: compute top-r right singular vectors
    # scipy.sparse.linalg.svds is more efficient for large d
    r = min(n_components, min(n, d) - 1)
    if r < 1:
        return np.zeros(n)

    try:
        from scipy.sparse.linalg import svds
        # svds returns singular values in ASCENDING order → reverse
        _, _, Vt = svds(X.astype(np.float64), k=r)
        Vt = Vt[::-1]  # shape: (r, d), rows = top-r singular vectors
    except Exception:
        # Fallback to full SVD if svds fails (e.g., too few samples)
        _, _, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
        Vt = Vt[:r]

    # For each client i, compute reconstruction error:
    # x̂_i = Vᵀ (V x_i) = V^T (V x_i)
    # error_i = ||x_i - x̂_i||²
    V = Vt.T  # shape: (d, r) — principal component matrix

    # Project and reconstruct: X_hat = X @ V @ V.T
    X_projected = X @ V          # (n, r) — coordinates in PC space
    X_reconstructed = X_projected @ V.T  # (n, d) — reconstructed updates
    residuals = X - X_reconstructed      # (n, d) — reconstruction error

    spectral_scores = np.sum(residuals ** 2, axis=1)  # (n,) — L2 squared error
    return spectral_scores.astype(np.float64)


def compute_mahalanobis_scores(
    updates_matrix: np.ndarray,
    n_components: int = 10,
    reg_eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute Mahalanobis distance scores for each client update.

    For high-dimensional data (d >> n), the full covariance matrix C ∈ ℝ^{d×d}
    is singular. We compute Mahalanobis distance in the reduced SVD space
    (top-r components) for numerical stability.

    Mahalanobis distance in the r-dimensional PC space:
        Let Z = X @ V_r   (n × r projection coordinates)
        Let Σ_z = Z^T Z / n   (r × r covariance in reduced space)
        mahal_i = z_i^T Σ_z^{-1} z_i

    Parameters
    ----------
    updates_matrix : np.ndarray, shape (n_clients, d)
        Raw client updates (centred internally).
    n_components : int
        Dimensionality of the reduced space.
    reg_eps : float
        Regularisation added to diagonal of Σ_z for numerical stability.

    Returns
    -------
    np.ndarray, shape (n_clients,)
        Mahalanobis distance scores (higher = more anomalous).
    """
    n, d = updates_matrix.shape
    if n < 2:
        return np.zeros(n)

    mean_update = updates_matrix.mean(axis=0)
    X = updates_matrix - mean_update  # (n, d)

    r = min(n_components, min(n, d) - 1)
    if r < 1:
        return np.zeros(n)

    try:
        from scipy.sparse.linalg import svds
        _, _, Vt = svds(X.astype(np.float64), k=r)
        Vt = Vt[::-1]
    except Exception:
        _, _, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
        Vt = Vt[:r]

    V = Vt.T  # (d, r)

    # Project X into the r-dimensional PC space
    Z = X @ V  # (n, r)

    # Compute covariance in the reduced space
    Sigma_z = (Z.T @ Z) / n  # (r, r)

    # Regularise for numerical stability
    Sigma_z += reg_eps * np.eye(r)

    # Inverse
    try:
        Sigma_z_inv = np.linalg.inv(Sigma_z)
    except np.linalg.LinAlgError:
        Sigma_z_inv = np.linalg.pinv(Sigma_z)

    # Mahalanobis distance: z_i^T Σ^{-1} z_i
    # Equivalent to: diag(Z @ Sigma_z_inv @ Z^T)
    mahal_scores = np.einsum("ij,jk,ik->i", Z, Sigma_z_inv, Z)  # (n,)
    return mahal_scores.astype(np.float64)


def compute_cosine_deviation_scores(
    updates_matrix: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Compute cosine deviation from the mean update direction.

    cosine_dev_i = 1 - cos(g_i, μ)
               = 1 - (g_i · μ) / (||g_i|| · ||μ||)

    Range: [0, 2]. 0 = perfectly aligned; 2 = perfectly anti-aligned.
    Score of 1 = orthogonal (90°).

    Parameters
    ----------
    updates_matrix : np.ndarray, shape (n_clients, d)
    eps : float
        Small constant for numerical stability in division.

    Returns
    -------
    np.ndarray, shape (n_clients,)
        Cosine deviation scores (higher = more anomalous).
    """
    n, d = updates_matrix.shape
    if n < 2:
        return np.zeros(n)

    mean_update = updates_matrix.mean(axis=0)  # (d,)
    mean_norm = np.linalg.norm(mean_update) + eps

    update_norms = np.linalg.norm(updates_matrix, axis=1) + eps  # (n,)

    dot_products = updates_matrix @ mean_update  # (n,)
    cos_similarities = dot_products / (update_norms * mean_norm)

    # Clip to [-1, 1] for numerical safety
    cos_similarities = np.clip(cos_similarities, -1.0, 1.0)
    cosine_deviations = 1.0 - cos_similarities  # [0, 2]

    return cosine_deviations.astype(np.float64)


def normalise_scores(scores: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Min-max normalise scores to [0, 1].

    This is needed before combining multiple score types with different
    scales (spectral error can be large; cosine deviation is in [0, 2]).

    Parameters
    ----------
    scores : np.ndarray
    eps : float

    Returns
    -------
    np.ndarray in [0, 1]
    """
    s_min = scores.min()
    s_max = scores.max()
    if s_max - s_min < eps:
        return np.zeros_like(scores)
    return (scores - s_min) / (s_max - s_min + eps)
