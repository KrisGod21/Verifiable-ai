"""Build an auditable source-rule to verifier-policy traceability table."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def build_traceability(artifact_path: Path, output_path: Path) -> List[Dict[str, Any]]:
    """Translate combined-json-like ``security_rules`` metadata into CSV.

    Expected input: ``{"security_rules": [{"rule_id", "source", "location",
    "execution_metadata"}, ...]}``.  Missing source or execution metadata is
    reported explicitly, so the artifact cannot silently imply completeness.
    """
    artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for rule in artifact.get("security_rules", []):
        source = rule.get("source")
        execution = rule.get("execution_metadata")
        rows.append({
            "rule_id": rule.get("rule_id", "missing"),
            "description": rule.get("description", ""),
            "source": source or "MISSING",
            "location": rule.get("location", "MISSING"),
            "execution_metadata": json.dumps(execution, sort_keys=True) if execution else "MISSING",
            "trace_status": "complete" if source and execution else "incomplete",
        })
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rule_id", "description", "source", "location", "execution_metadata", "trace_status"])
        writer.writeheader()
        writer.writerows(rows)
    return rows
