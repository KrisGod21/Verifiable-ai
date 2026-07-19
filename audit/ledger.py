"""Hash-chained local ledger for auditable verifier decisions.

This is a lightweight blockchain-style prototype, not a distributed consensus
network.  Each entry commits to the previous entry hash, making tampering in a
saved ledger detectable during local verification.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


class AuditLedger:
    """Append verifier decisions to a deterministic hash chain."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._previous_hash = "0" * 64
        if self.path.exists():
            for entry in self._entries():
                self._previous_hash = entry["entry_hash"]

    @staticmethod
    def _canonical(payload: Dict[str, Any]) -> str:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    def append(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Commit one update decision and return the ledger entry."""
        body = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "previous_hash": self._previous_hash,
            **payload,
        }
        entry_hash = hashlib.sha256(self._canonical(body).encode("utf-8")).hexdigest()
        entry = {**body, "entry_hash": entry_hash}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(self._canonical(entry) + "\n")
        self._previous_hash = entry_hash
        return entry

    def _entries(self) -> Iterable[Dict[str, Any]]:
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    def verify_chain(self) -> bool:
        """Return whether every saved entry has a valid predecessor/hash."""
        previous_hash = "0" * 64
        for entry in self._entries():
            expected = entry.get("entry_hash")
            body = {key: value for key, value in entry.items() if key != "entry_hash"}
            actual = hashlib.sha256(self._canonical(body).encode("utf-8")).hexdigest()
            if entry.get("previous_hash") != previous_hash or expected != actual:
                return False
            previous_hash = expected
        return True
