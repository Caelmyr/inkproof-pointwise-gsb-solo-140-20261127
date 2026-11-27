"""Robust bar placement and drift-separated release-line calculations.

The functions in this module are intentionally plain and array based so the
numerical rules can be tested without Flask or image fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence
import re

import numpy as np

from .models import PressError, number


def normalize_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9一-鿿]+", "", str(key).lower())


def numeric_setting(settings: dict, keys: Sequence[str], default=None):
    for key in keys:
        if key in settings and settings[key] is not None:
            return settings[key]
    normalized = {normalize_key(key): value for key, value in settings.items()}
    for key in keys:
        value = normalized.get(normalize_key(key))
        if value is not None:
            return value
    return default


def float_pair(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, dict):
        for left_key, right_key in (("start", "end"), ("left", "right"), ("min", "max"), ("lo", "hi")):
            if left_key in value and right_key in value:
                value = [value[left_key], value[right_key]]
                break
        else:
            if "ends" in value:
                value = value["ends"]
            elif "range" in value:
                value = value["range"]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PressError(f"{label}须为两个数，例如 [-6, 6]。")
    left = number(value[0], label + "左端", -1800, 1800)
    right = number(value[1], label + "右端", -1800, 1800)
    if left > right:
        left, right = right, left
    return left, right


def bar_window(settings: dict) -> tuple[float, float]:
    value = numeric_setting(settings, (
        "barEnds", "barRange", "barBounds", "barLimits", "barSpan", "barWindow", "ends", "range",
        "横杆两端", "横杆范围", "横杆可调两端", "调整范围", "版位范围",
    ))
    if value is None:
        bar = settings.get("bar")
        if isinstance(bar, dict):
            value = bar.get("ends") or bar.get("range") or bar
        elif isinstance(bar, (list, tuple)):
            value = bar
    if value is None:
        left = numeric_setting(settings, ("barLeft", "leftEnd", "startEnd"))
        right = numeric_setting(settings, ("barRight", "rightEnd", "endEnd"))
        if left is not None and right is not None:
            value = [left, right]
    if value is None:
        return -8.0, 8.0
    return float_pair(value, "横杆调整范围")


def drift_vectors(settings: dict, *, default_step: float = 0.5) -> list[tuple[float, float]]:
    """Return the drift scenarios that must be checked.

    A scalar play/clearance is treated as a symmetric one-sided bound.  Explicit
    ``drifts`` may contain x shifts or ``[dx, dy]`` vectors and take precedence.
    """
    explicit = numeric_setting(settings, ("drifts", "driftOffsets", "shifts", "wander", "走偏量", "同次走偏", "走偏方案"))
    if explicit is not None:
        if not isinstance(explicit, (list, tuple)) or not explicit:
            raise PressError("走偏量列表至少包含一项。")
        result = []
        for item in explicit:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                result.append((float(item), 0.0))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                result.append((
                    number(item[0], "横向走偏量", -1800, 1800),
                    number(item[1], "纵向走偏量", -1800, 1800),
                ))
            elif isinstance(item, dict):
                dx = item.get("dx", item.get("x", 0))
                dy = item.get("dy", item.get("y", 0))
                result.append((number(dx, "横向走偏量", -1800, 1800), number(dy, "纵向走偏量", -1800, 1800)))
            else:
                raise PressError("每个走偏量应为数字或 [横偏, 纵偏]。")
        return result

    window = numeric_setting(settings, ("driftWindow", "driftRange", "clearanceRange", "playRange"))
    if window is not None:
        low, high = float_pair(window, "走偏范围")
    else:
        play = numeric_setting(settings, ("play", "clearance", "slop", "gap", "wiggle", "压印游隙", "游隙量", "游隙"))
        if play is None:
            return [(0.0, 0.0)]
        if isinstance(play, (list, tuple)):
            low, high = float_pair(play, "压印游隙")
        else:
            radius = number(play, "压印游隙", 0, 1800)
            low, high = -radius, radius
    step = number(
        numeric_setting(settings, ("driftStep", "playStep", "clearanceStep"), default_step),
        "游隙取样步长", 0.01, 100,
    )
    requested = int(np.ceil((high - low) / step)) + 1
    count = min(max(2, requested), 401)
    values = np.linspace(low, high, count, dtype=np.float64)
    vectors = [(float(value), 0.0) for value in values]
    if not any(abs(x) < 1e-10 and abs(y) < 1e-10 for x, y in vectors):
        vectors.append((0.0, 0.0))
    return sorted(set(vectors), key=lambda item: (item[0], item[1]))


def candidate_positions(left: float, right: float, step: float | None = None, maximum: int = 2401):
    span = max(0.0, right - left)
    if step is None:
        requested = max(0.05, span / 160)
    else:
        requested = number(step, "版位搜索步长", 0.01, 100)
    count = int(np.ceil(span / requested)) + 1 if span else 1
    if count > maximum:
        count = maximum
    if count == 1:
        return np.array([left], dtype=np.float64)
    return np.linspace(left, right, count, dtype=np.float64)


@dataclass(frozen=True)
class PositionScore:
    position: float
    line_ink: float
    blank_ink: float
    line_margin: float
    blank_margin: float
    bottleneck: float
    evidence_complete: bool
    line_evidence: float
    blank_evidence: float
    offsets: tuple[tuple[float, float], ...] = ()

    @property
    def feasible(self) -> bool:
        return self.evidence_complete and self.line_margin >= -1e-7 and self.blank_margin >= -1e-7

    def public(self) -> dict[str, Any]:
        return {
            "position": round(self.position, 4),
            "lineInk": round(self.line_ink, 5),
            "blankInk": round(self.blank_ink, 5),
            "lineMargin": round(self.line_margin, 5),
            "blankMargin": round(self.blank_margin, 5),
            "bottleneck": round(self.bottleneck, 5),
            "feasible": self.feasible,
            "evidenceComplete": self.evidence_complete,
            "lineEvidence": round(self.line_evidence, 4),
            "blankEvidence": round(self.blank_evidence, 4),
            "offsets": [[round(x, 4), round(y, 4)] for x, y in self.offsets],
        }


def choose_single_position(
    score: Callable[[float], PositionScore],
    left: float,
    right: float,
    *,
    step: float | None = None,
    refine: int = 7,
) -> tuple[PositionScore | None, PositionScore]:
    """Choose one max-min-margin position.

    Returns ``(best_feasible, least_bad_attempt)``.  The second value lets the
    UI report how far an impossible request is from its two bottom lines.
    """
    positions = candidate_positions(left, right, step)
    scores = [score(float(position)) for position in positions]
    feasible = [item for item in scores if item.feasible]

    def rank(item: PositionScore):
        return (item.bottleneck, item.line_margin + item.blank_margin, -abs(item.position))

    attempt = max(scores, key=rank)
    if not feasible:
        return None, attempt

    best = max(feasible, key=rank)
    radius = (right - left) / max(1, len(positions) - 1) if len(positions) > 1 else 1.0
    radius = max(radius, 0.25)
    for _ in range(max(0, refine)):
        trials = []
        for factor in (-1.0, -0.5, 0.5, 1.0):
            position = min(right, max(left, best.position + radius * factor))
            if abs(position - best.position) > 1e-10:
                trials.append(score(position))
        candidates = [best, *trials]
        next_best = max((item for item in candidates if item.feasible), key=rank, default=best)
        if abs(next_best.position - best.position) < 1e-9:
            radius *= 0.5
        else:
            best = next_best
            radius *= 0.75
        radius = max(radius * 0.6, 0.004)
    return best, best


def runs_from_flags(flags: Sequence[bool], distance: Sequence[float]):
    """Yield contiguous true runs without ever joining separate flag arrays."""
    flags = np.asarray(flags, dtype=bool)
    distance = np.asarray(distance, dtype=np.float64)
    padded = np.concatenate(([0], flags.astype(np.int8), [0]))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return [
        {
            "start": int(start),
            "stop": int(stop),
            "from": float(distance[start]),
            "to": float(distance[stop - 1]),
            "length": float(distance[stop - 1] - distance[start]),
            "samples": int(stop - start),
        }
        for start, stop in zip(starts, stops)
    ]


def review_drift_scenarios(
    coverage: np.ndarray,
    valid: np.ndarray,
    distance: np.ndarray,
    drifts: Sequence[tuple[float, float] | float],
    *,
    threshold: float,
    pixel_mm: float = 1.0,
):
    """Measure missing-ink runs independently for every drift.

    ``coverage`` and ``valid`` have shape ``(scenario, sample)``.  A false valid
    sample is evidence-free and both prevents that point being called a leak and
    breaks contiguity, so leaks from different drifts can never be concatenated.
    """
    coverage = np.asarray(coverage, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if coverage.ndim != 2 or valid.shape != coverage.shape:
        raise PressError("走偏复查数据须为按方案、按取样点排列的二维数组。")
    if len(drifts) != coverage.shape[0]:
        raise PressError("走偏量数量与复查方案不一致。")
    distance = np.asarray(distance, dtype=np.float64)
    if distance.shape != (coverage.shape[1],):
        raise PressError("距离数组与取样点数量不一致。")

    reports = []
    for index, drift in enumerate(drifts):
        if isinstance(drift, (int, float)):
            dx, dy = float(drift), 0.0
        else:
            dx, dy = float(drift[0]), float(drift[1])
        missing = valid[index] & (coverage[index] < threshold)
        unknown = ~valid[index]
        leak_runs = runs_from_flags(missing, distance)
        evidence_runs = runs_from_flags(unknown, distance)
        longest = max(leak_runs, key=lambda item: item["length"], default=None)
        reports.append({
            "index": index,
            "driftX": round(dx, 4),
            "driftY": round(dy, 4),
            "drift": [round(dx, 4), round(dy, 4)],
            "longestPx": round(longest["length"], 4) if longest else 0.0,
            "longestMm": round((longest["length"] if longest else 0.0) * pixel_mm, 4),
            "run": longest,
            "leakRuns": leak_runs,
            "evidenceRuns": evidence_runs,
            "leakSamples": int(missing.sum()),
            "unknownSamples": int(unknown.sum()),
            "evidenceCoverage": round(float(valid[index].mean()), 5),
        })

    def worst_rank(report):
        run = report["run"]
        return (
            report["longestPx"],
            run["samples"] if run else 0,
            len(report["leakRuns"]),
            -abs(report["driftX"]) - abs(report["driftY"]),
        )

    worst = max(reports, key=worst_rank)
    tied = [
        report["drift"] for report in reports
        if abs(report["longestPx"] - worst["longestPx"]) < 1e-8
    ]
    result = {"worst": worst, "scenarios": reports, "tiedDrifts": tied}
    result.update({
        "longestContinuousMissingPx": worst["longestPx"],
        "longestContinuousMissingMm": worst["longestMm"],
        "causingDrift": worst["drift"],
        "causingDriftX": worst["driftX"],
        "causingDriftY": worst["driftY"],
    })
    return result


# Compatibility names for callers that describe the same two calculations in
# printing-domain language.
solve_bar_position = choose_single_position
longest_drift_loss = review_drift_scenarios
continuous_missing_by_drift = review_drift_scenarios
