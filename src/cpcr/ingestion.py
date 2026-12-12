"""
Layer A: Data Acquisition, Time-Alignment, and Data-Quality Diagnostics.
Implements Table 9 handling of missing, stale, clock-skewed, or conflicting signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class TelemetrySample:
    asset_id: str
    metric: str
    value: Optional[float]
    timestamp: float          # seconds from epoch or relative clock
    source_clock_offset: float = 0.0
    redundant_value: Optional[float] = None


@dataclass
class DataQualityReport:
    overall_confidence: float
    missing_signals: List[str] = field(default_factory=list)
    stale_signals: List[str] = field(default_factory=list)
    clock_skewed_signals: List[str] = field(default_factory=list)
    conflicting_signals: List[str] = field(default_factory=list)
    uncertainty_multiplier: float = 1.0
    abstain_recommended: bool = False
    reasons: List[str] = field(default_factory=list)


class TelemetryIngestor:
    """Validates, time-aligns, and scores industrial historian/SCADA telemetry."""

    def __init__(
        self,
        max_staleness_sec: float = 30.0,
        max_clock_skew_sec: float = 5.0,
        max_conflict_rel: float = 0.15,
        confidence_abstain_threshold: float = 0.65,
    ) -> None:
        self.max_staleness_sec = max_staleness_sec
        self.max_clock_skew_sec = max_clock_skew_sec
        self.max_conflict_rel = max_conflict_rel
        self.confidence_abstain_threshold = confidence_abstain_threshold

    def ingest(
        self,
        samples: List[TelemetrySample],
        reference_time: float,
    ) -> tuple[Dict[str, float], DataQualityReport]:
        """
        Time-align signals, flag anomalies, and compute confidence + uncertainty multiplier.
        """
        aligned: Dict[str, float] = {}
        missing: List[str] = []
        stale: List[str] = []
        skewed: List[str] = []
        conflicting: List[str] = []
        reasons: List[str] = []

        confidence = 1.0
        unc_mult = 1.0

        for s in samples:
            key = f"{s.asset_id}.{s.metric}"
            if s.value is None or (isinstance(s.value, float) and np.isnan(s.value)):
                missing.append(key)
                confidence -= 0.25
                unc_mult += 0.50
                reasons.append(f"Missing signal: {key}")
                continue

            # Clock skew check & re-alignment
            if abs(s.source_clock_offset) > self.max_clock_skew_sec:
                skewed.append(key)
                confidence -= 0.15
                unc_mult += 0.30
                reasons.append(
                    f"Clock skew {s.source_clock_offset:.1f}s on {key} exceeds {self.max_clock_skew_sec:.1f}s"
                )
            aligned_ts = s.timestamp - s.source_clock_offset

            # Staleness check
            age = reference_time - aligned_ts
            if age > self.max_staleness_sec:
                stale.append(key)
                confidence -= 0.20
                unc_mult += 0.40
                reasons.append(f"Stale signal {key} (age {age:.1f}s > {self.max_staleness_sec:.1f}s)")

            # Redundant sensor conflict check
            if s.redundant_value is not None and abs(s.value) > 1e-6:
                rel_diff = abs(s.value - s.redundant_value) / max(abs(s.value), 1e-6)
                if rel_diff > self.max_conflict_rel:
                    conflicting.append(key)
                    confidence -= 0.25
                    unc_mult += 0.60
                    reasons.append(
                        f"Conflicting sensors on {key}: {s.value:.2f} vs {s.redundant_value:.2f} ({rel_diff*100:.1f}%)"
                    )

            aligned[key] = float(s.value)

        confidence = float(np.clip(confidence, 0.0, 1.0))
        abstain = confidence < self.confidence_abstain_threshold

        report = DataQualityReport(
            overall_confidence=confidence,
            missing_signals=missing,
            stale_signals=stale,
            clock_skewed_signals=skewed,
            conflicting_signals=conflicting,
            uncertainty_multiplier=unc_mult,
            abstain_recommended=abstain,
            reasons=reasons,
        )
        return aligned, report
