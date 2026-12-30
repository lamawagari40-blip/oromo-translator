"""Execution monitoring — privacy-conscious translation telemetry.

Records execution metadata for every translation request without storing
sensitive user text.

Fields:
    direction          : e.g. "en->om"
    selected_engine    : dictionary | dictionary_partial | neural_model | failed
    dictionary_match   : bool
    model_loaded       : bool
    model_invoked      : bool
    inference_ms       : float
    output_generated   : bool
    error_status       : str | None
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Optional


@dataclass
class TranslationTelemetry:
    direction: str
    selected_engine: str
    dictionary_match: bool
    model_loaded: bool
    model_invoked: bool
    inference_ms: float
    output_generated: bool
    error_status: Optional[str] = None
    timestamp_utc: str = ""

    def to_dict(self):
        d = asdict(self)
        if not d["timestamp_utc"]:
            d["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        return d


class ExecutionMonitor:
    """In-memory bounded telemetry store (privacy-conscious)."""

    def __init__(self, max_records: int = 500):
        self.max_records = max_records
        self._records: List[dict] = []

    def record_result(self, result: dict, model_loaded: bool = True) -> dict:
        """Record telemetry from an orchestrator result dictionary."""
        meta = result.get("meta", {}) or {}
        source = result.get("source", "failed")
        text = result.get("text", "") or ""
        ok = bool(result.get("ok", False))
        reason = result.get("reason", "")

        output_generated = bool(text.strip()) and source != "failed"
        error_status = None
        if source == "failed":
            error_status = reason or "generation_failed"
        elif source == "neural_model" and not ok:
            # Not a crash — low-confidence neural warning, keep as status note
            error_status = reason or "low_confidence"

        telemetry = TranslationTelemetry(
            direction=meta.get("direction", f"{result.get('src','?')}->{result.get('tgt','?')}"),
            selected_engine=source,
            dictionary_match=bool(meta.get("dictionary_match", False)),
            model_loaded=bool(model_loaded),
            model_invoked=bool(meta.get("model_invoked", False)),
            inference_ms=float(meta.get("inference_ms", 0.0)),
            output_generated=output_generated,
            error_status=error_status,
        ).to_dict()

        self._records.append(telemetry)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records:]
        return telemetry

    def get_records(self) -> List[dict]:
        return list(self._records)

    def summary(self) -> dict:
        total = len(self._records)
        if total == 0:
            return {
                "total_requests": 0,
                "dictionary_hit_rate": 0.0,
                "neural_fallback_rate": 0.0,
                "failure_rate": 0.0,
                "avg_latency_ms": 0.0,
            }

        dict_hits = sum(1 for r in self._records if r["selected_engine"].startswith("dictionary"))
        neural = sum(1 for r in self._records if r["selected_engine"] == "neural_model")
        failures = sum(1 for r in self._records if r["selected_engine"] == "failed")
        avg_ms = sum(r["inference_ms"] for r in self._records) / total

        return {
            "total_requests": total,
            "dictionary_hit_rate": round(100.0 * dict_hits / total, 2),
            "neural_fallback_rate": round(100.0 * neural / total, 2),
            "failure_rate": round(100.0 * failures / total, 2),
            "avg_latency_ms": round(avg_ms, 2),
        }

    def clear(self):
        self._records.clear()
