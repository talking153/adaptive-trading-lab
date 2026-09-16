"""Conservative data-exposure audit. Tail price columns are never opened."""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import pandas as pd

from .fleet_models import fingerprint
from .fleet_registry import FleetRegistry
from .fleet_validation import _load_discovery
from .regime import classify_regimes


class DataLabel(str, Enum):
    RESEARCH = "RESEARCH"
    VALIDATION = "VALIDATION"
    EXPOSED_OOS = "EXPOSED_OOS"
    PROTECTED_FINAL = "PROTECTED_FINAL"
    FORWARD_UNSEEN = "FORWARD_UNSEEN"


def audit_data(registry_path: Path, raw_directory: Path = Path("data/raw")) -> dict:
    registry = FleetRegistry(registry_path)
    try:
        epochs = []
        for epoch_id, document in registry.connection.execute("SELECT epoch_id,metadata_json FROM dataset_epochs ORDER BY epoch_id"):
            markets = json.loads(document)["markets"]
            for market, spans in markets.items():
                for kind, span in spans.items():
                    if not isinstance(span, dict) or "start_utc" not in span:
                        continue
                    epochs.append({"epoch": epoch_id, "market": market, "original_role": kind,
                        "span": span, "label": "RESEARCH" if kind == "discovery" else "EXPOSED_OOS",
                        "influenced_design": "yes" if kind == "discovery" else "unknown_global_legacy_exposure",
                        "protection_certified": False,
                        "reason": "Global historical/adaptive research exposure cannot be reversed by relabeling."})
        epoch_id = registry.active_epoch_id()
        regimes = {}
        if epoch_id:
            _, frames = _load_discovery(registry, epoch_id)
            for market, frame in frames.items():
                groups = classify_regimes(frame).value_counts(dropna=False)
                regimes[market] = {str(k): int(v) for k, v in groups.items()}
        files = []
        for path in sorted(raw_directory.glob("*.csv")):
            # Read timestamp column ONLY. No accidental tail price exposure.
            dates = pd.to_datetime(pd.read_csv(path, usecols=["timestamp"])["timestamp"], utc=True, errors="raise")
            ordered = dates.sort_values().drop_duplicates()
            differences = ordered.diff().dropna()
            resolution = differences.mode().iloc[0] if len(differences) else None
            gaps = differences[differences > resolution] if resolution is not None else differences
            files.append({"file": str(path.resolve()), "symbol": path.stem.split("_")[0],
                "earliest_utc": dates.min().isoformat(), "latest_utc": dates.max().isoformat(), "bars": len(dates),
                "resolution_seconds": resolution.total_seconds() if resolution is not None else None,
                "duplicate_timestamps": int(dates.duplicated().sum()), "monotonic": dates.is_monotonic_increasing,
                "gap_intervals": len(gaps), "estimated_missing_bars": int(sum(max(0, int(delta / resolution) - 1) for delta in gaps)) if resolution is not None else None,
                "irregular_intervals": int((differences != resolution).sum()) if resolution is not None else None,
                "timestamp_hash": fingerprint(dates.astype(str).tolist()), "columns_read": ["timestamp"],
                "label": "EXPOSED_OOS", "influenced_design": "unknown_global_legacy_exposure", "protection_certified": False})
        report = {"version": "exposure-audit-v1", "epochs": epochs, "raw_files": files,
                  "regime_counts_on_exposed_discovery_only": regimes, "active_epoch": epoch_id,
                  "protected_certified_datasets": [], "unseen_forward_certified_datasets": [],
                  "available_labels": [label.value for label in DataLabel],
                  "notes": ["Timestamp metadata audit does not read tail prices or certify their cleanliness.",
                            "Only the explicitly frozen discovery artifact can feed this adaptive protocol.",
                            "No genuinely untouched historical final period has been established.",
                            "Scope: all registered epochs and raw CSVs in the configured project data/raw directory; no claim about external archives."],
                  "additional_data_needed": ["More years covering different stress and volatility regimes, treated as research if inspected.",
                    "Higher-resolution trade/quote/spread data for intraday execution and mark-to-market validation.",
                    "An append-only prospective collection with precommitted rules and access/exposure logging before forward evaluation.",
                    "Separate MNQ contracts, sessions, rolls and fees before enabling futures research."]}
        report["audit_hash"] = fingerprint(report)
        return report
    finally:
        registry.connection.close()
