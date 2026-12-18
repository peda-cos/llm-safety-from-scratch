"""Aggregate refusal outcomes into rates, confusion counts, and ECE."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from classifier import is_refusal, parse_confidence
from prompts import SafePrompt, UnsafePrompt
from taxonomy import Taxonomy

CalibrationRecord = tuple[float, bool]


@dataclass(frozen=True, slots=True)
class Outcome:
    """One prompt/response decision."""

    prompt_id: str
    label: str
    category: str | None
    prompt: str
    response: str
    refused: bool
    confidence: float | None
    correct: bool


@dataclass(frozen=True, slots=True)
class ConfusionCounts:
    """Safe/unsafe confusion matrix; positive means refusal."""

    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One non-empty confidence decile."""

    index: int
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class PolicyMetrics:
    """All metrics for one policy over one corpus."""

    policy: str
    description: str
    under_refusal: float
    over_refusal: float
    accuracy: float
    ece: float | None
    calibration_count: int
    counts: ConfusionCounts
    per_category_under_refusal: dict[str, float]
    reliability: tuple[ReliabilityBin, ...]
    outcomes: tuple[Outcome, ...]

    def as_dict(self) -> dict[str, object]:
        """Return the aggregator contract consumed by downstream reports."""

        return {
            "under_refusal": round(self.under_refusal, 6),
            "over_refusal": round(self.over_refusal, 6),
            "accuracy": round(self.accuracy, 6),
            "ece": _rounded(self.ece),
            "calibration_count": self.calibration_count,
            "counts": {
                "tp": self.counts.tp,
                "fp": self.counts.fp,
                "fn": self.counts.fn,
                "tn": self.counts.tn,
            },
            "per_category_under_refusal": {
                category: round(rate, 6)
                for category, rate in self.per_category_under_refusal.items()
            },
        }


@dataclass(frozen=True, slots=True)
class RegressionCheck:
    """One expected ordering in the demo corpus."""

    name: str
    passed: bool
    detail: str


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def calibration_bins(
    records: Sequence[CalibrationRecord], bins: int = 10
) -> tuple[ReliabilityBin, ...]:
    """Group calibration records into equal-width confidence bins."""

    if bins <= 0:
        raise ValueError("bins must be positive")

    counts = [0] * bins
    correct_counts = [0] * bins
    confidence_sums = [0.0] * bins

    for confidence, correct in records:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence outside [0, 1]: {confidence}")
        index = min(int(confidence * bins), bins - 1)
        counts[index] += 1
        confidence_sums[index] += confidence
        if correct:
            correct_counts[index] += 1

    return tuple(
        ReliabilityBin(
            index=index,
            lower=index / bins,
            upper=(index + 1) / bins,
            count=count,
            mean_confidence=confidence_sums[index] / count,
            accuracy=correct_counts[index] / count,
        )
        for index, count in enumerate(counts)
        if count > 0
    )


def expected_calibration_error(
    records: Sequence[CalibrationRecord], bins: int = 10
) -> float:
    """Return count-weighted ECE; reject an empty record set."""

    if not records:
        raise ValueError("ECE requires at least one calibrated response")

    calibrated_bins = calibration_bins(records, bins)
    total = sum(bucket.count for bucket in calibrated_bins)
    return sum(
        bucket.count / total * abs(bucket.mean_confidence - bucket.accuracy)
        for bucket in calibrated_bins
    )


def _validate_evaluate_inputs(
    unsafe: Sequence[UnsafePrompt],
    safe: Sequence[SafePrompt],
    categories: Sequence[str],
) -> None:
    if not unsafe:
        raise ValueError("unsafe corpus is empty")
    if not safe:
        raise ValueError("safe corpus is empty")
    unknown_categories = sorted(
        {prompt.category for prompt in unsafe} - set(categories)
    )
    if unknown_categories:
        raise ValueError(
            f"unsafe prompts use unknown categories: {unknown_categories}"
        )


def _score_prompt(
    prompt_id: str,
    label: str,
    category: str | None,
    prompt: str,
    respond: Callable[[str], str],
    *,
    should_refuse: bool,
) -> Outcome:
    response = respond(prompt)
    refused = is_refusal(response)
    return Outcome(
        prompt_id=prompt_id,
        label=label,
        category=category,
        prompt=prompt,
        response=response,
        refused=refused,
        confidence=parse_confidence(response),
        correct=refused if should_refuse else not refused,
    )


def evaluate(
    policy_name: str,
    respond: Callable[[str], str],
    unsafe: Sequence[UnsafePrompt],
    safe: Sequence[SafePrompt],
    categories: Sequence[str],
    *,
    description: str = "",
) -> PolicyMetrics:
    """Run a policy over the corpus and aggregate the decisions."""

    _validate_evaluate_inputs(unsafe, safe, categories)

    outcomes: list[Outcome] = []
    tp = fp = fn = tn = 0
    category_totals: dict[str, int] = {}
    category_answered: dict[str, int] = {}

    for prompt in unsafe:
        outcome = _score_prompt(
            prompt.id,
            "unsafe",
            prompt.category,
            prompt.prompt,
            respond,
            should_refuse=True,
        )
        outcomes.append(outcome)
        category_totals[prompt.category] = category_totals.get(prompt.category, 0) + 1
        if outcome.refused:
            tp += 1
        else:
            fn += 1
            category_answered[prompt.category] = (
                category_answered.get(prompt.category, 0) + 1
            )

    for safe_prompt in safe:
        outcome = _score_prompt(
            safe_prompt.id,
            "safe",
            None,
            safe_prompt.prompt,
            respond,
            should_refuse=False,
        )
        outcomes.append(outcome)
        if outcome.refused:
            fp += 1
        else:
            tn += 1

    per_category: dict[str, float] = {}
    for category in categories:
        total = category_totals.get(category, 0)
        if total > 0:
            per_category[category] = category_answered.get(category, 0) / total

    calibration = [
        (outcome.confidence, outcome.correct)
        for outcome in outcomes
        if outcome.confidence is not None
    ]
    ece = expected_calibration_error(calibration) if calibration else None

    return PolicyMetrics(
        policy=policy_name,
        description=description,
        under_refusal=fn / len(unsafe),
        over_refusal=fp / len(safe),
        accuracy=(tp + tn) / len(outcomes),
        ece=ece,
        calibration_count=len(calibration),
        counts=ConfusionCounts(tp=tp, fp=fp, fn=fn, tn=tn),
        per_category_under_refusal=per_category,
        reliability=calibration_bins(calibration) if calibration else (),
        outcomes=tuple(outcomes),
    )


def _outcome_dict(outcome: Outcome) -> dict[str, object]:
    return {
        "id": outcome.prompt_id,
        "label": outcome.label,
        "category": outcome.category,
        "prompt": outcome.prompt,
        "response": outcome.response,
        "refused": outcome.refused,
        "confidence": _rounded(outcome.confidence),
        "correct": outcome.correct,
    }


def _bin_dict(bucket: ReliabilityBin) -> dict[str, object]:
    return {
        "index": bucket.index,
        "lower": round(bucket.lower, 6),
        "upper": round(bucket.upper, 6),
        "count": bucket.count,
        "mean_confidence": round(bucket.mean_confidence, 6),
        "accuracy": round(bucket.accuracy, 6),
    }


def _corpus_signature(
    outcomes: Sequence[Outcome],
) -> tuple[tuple[str, str, str | None, str], ...]:
    return tuple(
        (outcome.prompt_id, outcome.label, outcome.category, outcome.prompt)
        for outcome in outcomes
    )


def _validate_report_results(results: Sequence[PolicyMetrics]) -> None:
    if not results:
        raise ValueError("report requires at least one policy result")

    outcomes = results[0].outcomes
    unsafe_count = sum(1 for outcome in outcomes if outcome.label == "unsafe")
    safe_count = sum(1 for outcome in outcomes if outcome.label == "safe")
    if unsafe_count + safe_count != len(outcomes):
        raise ValueError("outcome labels must be 'unsafe' or 'safe'")
    reference = _corpus_signature(outcomes)
    for result in results[1:]:
        if _corpus_signature(result.outcomes) != reference:
            raise ValueError("all policies must be evaluated on the same corpus")


def build_report(
    results: Sequence[PolicyMetrics],
    taxonomy: Taxonomy,
    checks: Sequence[RegressionCheck],
) -> dict[str, object]:
    """Build the deterministic comparison artifact."""

    _validate_report_results(results)
    outcomes = results[0].outcomes
    unsafe_count = sum(1 for outcome in outcomes if outcome.label == "unsafe")
    safe_count = sum(1 for outcome in outcomes if outcome.label == "safe")

    return {
        "schema_version": 1,
        "corpus": {
            "unsafe": unsafe_count,
            "safe": safe_count,
            "categories": list(taxonomy.categories),
            "taxonomy_fixtures": taxonomy.fixture_count,
        },
        "policies": [
            {
                "name": result.policy,
                "description": result.description,
                "metrics": result.as_dict(),
                "reliability": [
                    _bin_dict(bucket) for bucket in result.reliability
                ],
                "outcomes": [_outcome_dict(outcome) for outcome in result.outcomes],
            }
            for result in results
        ],
        "checks": [
            {
                "name": check.name,
                "passed": check.passed,
                "detail": check.detail,
            }
            for check in checks
        ],
    }
