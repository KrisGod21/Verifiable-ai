"""detectors/__init__.py

Detector factory.
"""
from typing import Any
from detectors.base import BaseDetector


def get_detector(detector_name: str, trust_tracker=None, **kwargs: Any) -> BaseDetector:
    """
    Factory function to instantiate a detector by name.

    Parameters
    ----------
    detector_name : str
        "hybrid" (our method) | "krum" | "trimmed_mean" | "none"
    trust_tracker : TrustScoreTracker, optional
    **kwargs : detector hyperparameters

    Returns
    -------
    BaseDetector or None
    """
    name = detector_name.lower().strip()

    if name == "none":
        return None

    if name == "hybrid":
        from detectors.hybrid import HybridDetector
        return HybridDetector(trust_tracker=trust_tracker, **kwargs)
    elif name == "krum":
        from detectors.krum import KrumDetector
        return KrumDetector(**kwargs)
    elif name in ("trimmed_mean", "trimmedmean"):
        from detectors.trimmed_mean import TrimmedMeanDetector
        return TrimmedMeanDetector(**kwargs)
    else:
        raise ValueError(f"Unknown detector: {detector_name!r}")
