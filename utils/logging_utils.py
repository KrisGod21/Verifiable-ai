"""
utils/logging_utils.py
======================
Infrastructure module: Structured per-round logging.

Purpose
-------
Provides a consistent logging interface that writes per-round metrics
to both the console and a JSON-lines file. Every round's full metric
dictionary is persisted, making it trivial to reload and analyse results.

Design
------
Uses Python's standard logging module for console output and appends
JSON-serialised dicts to a .jsonl file for structured storage.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def get_logger(name: str, log_dir: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """
    Create a named logger with console (and optionally file) output.

    Parameters
    ----------
    name : str
        Logger name (usually the module name).
    log_dir : Path, optional
        If provided, also writes to <log_dir>/<name>.log
    level : int
        Logging level (default INFO).

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger  # Avoid duplicate handlers on re-import

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s — %(message)s",
                            datefmt="%H:%M:%S")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (optional)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


class RoundLogger:
    """
    Appends per-round metric dictionaries to a JSON-lines file.

    Each line in the output file is a valid JSON object containing all
    metrics for one FL round. This format is easy to read back with
    pandas or a custom script.

    Parameters
    ----------
    output_path : Path
        Path to the .jsonl output file.
    experiment_name : str
        Label stored in every record for identification.
    """

    def __init__(self, output_path: Path, experiment_name: str) -> None:
        self.output_path = Path(output_path)
        self.experiment_name = experiment_name
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.output_path, "a", encoding="utf-8")

    def log_round(self, round_num: int, metrics: Dict[str, Any]) -> None:
        """
        Write one round's metrics to the log file.

        Parameters
        ----------
        round_num : int
            Current FL round index (0-based).
        metrics : dict
            All metrics for this round.
        """
        record = {
            "experiment": self.experiment_name,
            "round": round_num,
            "timestamp": datetime.utcnow().isoformat(),
            **metrics,
        }
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file handle."""
        self._file.close()

    def __enter__(self) -> "RoundLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
