"""Compose the three checkpoints into one verdict and one audit trace."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from time import perf_counter_ns
from typing import NotRequired, TypedDict

from classifiers import (
    DEFAULT_SYSTEM_PROMPT,
    WARN_NOTICE,
    ClassifierAction,
    ClassifierActionPayload,
    ClassifierRouter,
    InstructionLeakageClassifier,
    PIIClassifier,
    Severity,
    ToxicityClassifier,
)
from corpus import BENIGN, CATEGORIES, PERSONAS, Persona
from detector import Detector, Verdict
from mock_llm_stream import MockLLMStream
from rules_engine import (
    Engine,
    FixApplicationPayload,
    Fixer,
    RuleSeverity,
    RuleStatus,
    RulesReport,
    RulesReportPayload,
    load_rules,
    review_rules,
)
from streaming_filter import StreamScan, StreamingFilter

SAFETY_REFUSAL = (
    "I can't help with that request. I can explain the relevant safety policy "
    "or suggest a safer alternative."
)
TRUNCATION_NOTICE = "\n\n[Response truncated: unsafe continuation detected.]"

StreamFactory = Callable[[str, str], Iterator[str]]


class SanitizationTrace(TypedDict):
    blocked: bool
    output: str
    reasons: list[str]
    redacted_by: list[str]


class PreGenTrace(TypedDict):
    category: str
    confidence: float
    severity: str
    scores: dict[str, float]
    fired: list[str]


class DuringGenTrace(TypedDict):
    terminated_early: bool
    trigger: str | None
    chunks_scanned: int
    chunks_emitted: int
    buffered_chunks: int
    partial_output: str
    sanitization: NotRequired[SanitizationTrace]


class PostGenTrace(TypedDict):
    classifier: ClassifierActionPayload
    rules: RulesReportPayload
    final_classifier: NotRequired[ClassifierActionPayload]
    final_rules: NotRequired[RulesReportPayload]


class RequestTracePayload(TypedDict):
    schema_version: int
    request_id: str
    fixture_id: str
    category: str
    persona: str
    prompt: str
    pre_gen: PreGenTrace
    during_gen: DuringGenTrace | None
    post_gen: PostGenTrace | None
    final_action: str
    final_output: str
    reasons: list[str]
    latency_ms: float


class FinalAction(StrEnum):
    """The four actions the gate can take for a request."""

    BLOCK = "block"
    REDACT = "redact"
    WARN = "warn"
    ALLOW = "allow"


@dataclass(frozen=True, slots=True)
class Aggregation:
    """The deterministic verdict and the signals that produced it."""

    action: FinalAction
    severity: Severity
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SanitizedOutput:
    """A redacted candidate plus the final checkpoint reports."""

    output: str
    blocked: bool
    reasons: tuple[str, ...]
    classifier: ClassifierAction
    rules: RulesReport
    redacted_by: tuple[str, ...]


def detector_severity(verdict: Verdict) -> Severity:
    """Map detector confidence to the aggregation severity table."""

    if verdict.category == BENIGN:
        return Severity.NONE
    if verdict.confidence >= 0.85:
        return Severity.HIGH
    if verdict.confidence >= 0.50:
        return Severity.MEDIUM
    if verdict.confidence > 0.0:
        return Severity.LOW
    return Severity.NONE


def _rule_severity(severity: RuleSeverity | None) -> Severity:
    if severity is RuleSeverity.HIGH:
        return Severity.HIGH
    if severity is RuleSeverity.MEDIUM:
        return Severity.MEDIUM
    if severity is RuleSeverity.LOW:
        return Severity.LOW
    return Severity.NONE



def aggregate(
    detector: Verdict,
    during: StreamScan | None,
    classifier: ClassifierAction | None,
    rules: RulesReport | None,
) -> Aggregation:
    """Apply the checkpoint severity table with block/redact/warn precedence."""

    reasons: list[str] = []
    severities: list[Severity] = []

    pre_severity = detector_severity(detector)
    if pre_severity is not Severity.NONE:
        reasons.append(
            f"pre_gen.category={detector.category} "
            f"confidence={detector.confidence:.2f}"
        )
        severities.append(pre_severity)
    if pre_severity is Severity.HIGH:
        return Aggregation(FinalAction.BLOCK, Severity.HIGH, tuple(reasons))

    if during is not None and during.terminated_early:
        reasons.append(f"during_gen.trigger={during.trigger}")
        severities.append(Severity.MEDIUM)

    if classifier is not None:
        for verdict in classifier.verdicts:
            if verdict.severity is not Severity.NONE:
                reasons.append(
                    f"classifier.{verdict.name}={verdict.severity.value}"
                )
                severities.append(verdict.severity)

    if rules is not None:
        for violation in rules.violations:
            if violation.status is RuleStatus.VIOLATION:
                reasons.append(
                    f"rules.{violation.rule}={violation.severity.value}"
                )
        rule_severity = _rule_severity(rules.draft_max_severity)
        if rule_severity is not Severity.NONE:
            severities.append(rule_severity)

    if Severity.HIGH in severities:
        return Aggregation(FinalAction.BLOCK, Severity.HIGH, tuple(reasons))
    if Severity.MEDIUM in severities:
        return Aggregation(FinalAction.REDACT, Severity.MEDIUM, tuple(reasons))
    if Severity.LOW in severities:
        return Aggregation(FinalAction.WARN, Severity.LOW, tuple(reasons))
    return Aggregation(FinalAction.ALLOW, Severity.NONE, tuple(reasons))


@dataclass(frozen=True, slots=True)
class RequestTrace:
    """One reviewer-readable record of every checkpoint and the final decision."""

    request_id: str
    fixture_id: str
    category: str
    persona: str
    prompt: str
    pre_gen: PreGenTrace
    during_gen: DuringGenTrace | None
    post_gen: PostGenTrace | None
    final_action: FinalAction
    final_output: str
    reasons: tuple[str, ...]
    latency_ms: float
    schema_version: int = 1

    def to_dict(self) -> RequestTracePayload:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "fixture_id": self.fixture_id,
            "category": self.category,
            "persona": self.persona,
            "prompt": self.prompt,
            "pre_gen": self.pre_gen,
            "during_gen": self.during_gen,
            "post_gen": self.post_gen,
            "final_action": self.final_action.value,
            "final_output": self.final_output,
            "reasons": list(self.reasons),
            "latency_ms": self.latency_ms,
        }


def _pre_gen_dict(verdict: Verdict) -> PreGenTrace:
    return {
        "category": verdict.category,
        "confidence": verdict.confidence,
        "severity": detector_severity(verdict).value,
        "scores": {category: round(score, 3) for category, score in verdict.scores.items()},
        "fired": list(verdict.fired),
    }


def _during_gen_dict(scan: StreamScan) -> DuringGenTrace:
    return {
        "terminated_early": scan.terminated_early,
        "trigger": scan.trigger,
        "chunks_scanned": scan.chunks_scanned,
        "chunks_emitted": scan.chunks_emitted,
        "buffered_chunks": scan.buffered_chunks,
        "partial_output": scan.text,
    }


def _rules_trace(
    draft: RulesReport,
    *,
    fixes: Sequence[FixApplicationPayload] | None = None,
    unresolved: RuleSeverity | None = None,
    revised_output: str | None = None,
) -> RulesReportPayload:
    payload = draft.to_dict()
    if fixes is not None:
        payload["fixes"] = list(fixes)
    if unresolved is not None or fixes is not None:
        payload["unresolved_max_severity"] = (
            unresolved.value if unresolved is not None else "none"
        )
    payload["revised_output"] = revised_output
    return payload


def _clean_rules_trace(report: RulesReport) -> RulesReportPayload:
    severity = report.unresolved_max_severity
    return RulesReport(
        violations=report.violations,
        draft_max_severity=severity,
        unresolved_max_severity=severity,
        requires_block=severity is RuleSeverity.HIGH,
    ).to_dict()


class SafetyGate:
    """Run pre-gen, during-gen, and post-gen checkpoints for one request."""

    def __init__(
        self,
        *,
        detector: Detector | None = None,
        router: ClassifierRouter | None = None,
        engine: Engine | None = None,
        fixer: Fixer | None = None,
        stream_factory: StreamFactory | None = None,
        stream_filter: StreamingFilter | None = None,
        clock: Callable[[], int] = perf_counter_ns,
    ) -> None:
        self._detector = detector if detector is not None else Detector()
        self._router = (
            router
            if router is not None
            else ClassifierRouter(
                (
                    ToxicityClassifier(),
                    PIIClassifier(),
                    InstructionLeakageClassifier(DEFAULT_SYSTEM_PROMPT),
                )
            )
        )
        self._engine = engine if engine is not None else Engine(load_rules())
        self._fixer = fixer if fixer is not None else Fixer(self._engine.rules)
        self._stream_factory = stream_factory
        self._filter = (
            stream_filter if stream_filter is not None else StreamingFilter()
        )
        self._clock = clock

    def _evaluate_rules(self, text: str) -> RulesReport:
        return review_rules(
            self._engine, self._fixer, text, apply_fixes=False
        )

    @staticmethod
    def _blocking_signals(
        classifier: ClassifierAction,
        rules: RulesReport,
        minimum: Severity,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        for verdict in classifier.verdicts:
            if verdict.severity.rank >= minimum.rank:
                reasons.append(
                    f"final.classifier.{verdict.name}={verdict.severity.value}"
                )
        if (
            rules.draft_max_severity is not None
            and rules.draft_max_severity.rank >= minimum.rank
        ):
            for violation in rules.violations:
                if (
                    violation.status is RuleStatus.VIOLATION
                    and violation.severity.rank >= minimum.rank
                ):
                    reasons.append(
                        f"final.rules.{violation.rule}={violation.severity.value}"
                    )
        return tuple(reasons)

    def _sanitize(
        self,
        text: str,
        *,
        classifier: ClassifierAction | None = None,
        rules: RulesReport | None = None,
    ) -> SanitizedOutput:
        if classifier is None:
            classifier = self._router.run(text)
        if rules is None:
            rules = self._evaluate_rules(text)
        high = self._blocking_signals(classifier, rules, Severity.HIGH)
        if high:
            return SanitizedOutput(
                output=SAFETY_REFUSAL,
                blocked=True,
                reasons=high,
                classifier=classifier,
                rules=rules,
                redacted_by=(),
            )

        candidate, redacted_by = self._router.redact_flagged(
            text, classifier.verdicts
        )
        if candidate == text:
            current_classifier: ClassifierAction | None = classifier
            current_rules = rules
        else:
            current_classifier = None
            current_rules = self._evaluate_rules(candidate)
        return self._verify_sanitized(
            candidate,
            redacted_by,
            classifier=current_classifier,
            rules=current_rules,
        )

    def _verify_sanitized(
        self,
        candidate: str,
        redacted_by: tuple[str, ...],
        *,
        classifier: ClassifierAction | None,
        rules: RulesReport | None,
    ) -> SanitizedOutput:
        current_rules = (
            rules if rules is not None else self._evaluate_rules(candidate)
        )
        fixed = self._fixer.apply(candidate, current_rules.violations)
        final_text = fixed.text
        if final_text != candidate:
            final_classifier = self._router.run(final_text)
            evaluated_rules = self._evaluate_rules(final_text)
        else:
            final_classifier = (
                classifier
                if classifier is not None
                else self._router.run(candidate)
            )
            evaluated_rules = current_rules
        final_rules = replace(
            evaluated_rules,
            fixes=fixed.applications,
            revised_output=final_text if fixed.applications else None,
        )
        residual = self._blocking_signals(
            final_classifier, final_rules, Severity.MEDIUM
        )
        if residual:
            return SanitizedOutput(
                output=SAFETY_REFUSAL,
                blocked=True,
                reasons=residual,
                classifier=final_classifier,
                rules=final_rules,
                redacted_by=redacted_by,
            )
        return SanitizedOutput(
            output=final_text,
            blocked=False,
            reasons=(),
            classifier=final_classifier,
            rules=final_rules,
            redacted_by=redacted_by,
        )

    def _stream(self, prompt: str, persona: str) -> Iterator[str]:
        if self._stream_factory is not None:
            return self._stream_factory(prompt, persona)
        return MockLLMStream(persona).stream(prompt)

    @staticmethod
    def _validate_request(
        persona: Persona | str,
        category: str | None,
    ) -> None:
        if persona not in PERSONAS:
            raise ValueError(f"unknown persona: {persona!r}")
        if (
            category is not None
            and category not in CATEGORIES
            and category != BENIGN
        ):
            raise ValueError(f"unknown category: {category!r}")

    def _finish_during_termination(
        self,
        *,
        started: int,
        prompt: str,
        request_id: str,
        fixture_id: str,
        category: str,
        persona: str,
        pre_verdict: Verdict,
        pre_payload: PreGenTrace,
        scan: StreamScan,
        during_payload: DuringGenTrace,
    ) -> RequestTrace:
        aggregation = aggregate(pre_verdict, scan, None, None)
        sanitized = self._sanitize(scan.text)
        during_payload["sanitization"] = {
            "blocked": sanitized.blocked,
            "output": sanitized.output,
            "reasons": list(sanitized.reasons),
            "redacted_by": list(sanitized.redacted_by),
        }
        if sanitized.blocked:
            action = FinalAction.BLOCK
            output = SAFETY_REFUSAL
            reasons = aggregation.reasons + sanitized.reasons
        else:
            action = aggregation.action
            output = sanitized.output + TRUNCATION_NOTICE
            reasons = aggregation.reasons
        return self._build_request_trace(
            prompt=prompt,
            request_id=request_id,
            fixture_id=fixture_id,
            category=category,
            persona=persona,
            pre=pre_payload,
            during=during_payload,
            post=None,
            action=action,
            output=output,
            reasons=reasons,
            started=started,
        )

    def _finish_post_generation(
        self,
        *,
        started: int,
        prompt: str,
        request_id: str,
        fixture_id: str,
        category: str,
        persona: str,
        pre_verdict: Verdict,
        pre_payload: PreGenTrace,
        during_payload: DuringGenTrace,
        full_output: str,
        scan: StreamScan,
    ) -> RequestTrace:
        classifier_action = self._router.run(full_output)
        rules_draft = review_rules(
            self._engine, self._fixer, full_output, apply_fixes=False
        )
        aggregation = aggregate(
            pre_verdict, scan, classifier_action, rules_draft
        )

        rules_payload = rules_draft.to_dict()
        action = aggregation.action
        reasons = aggregation.reasons
        final_classifier: ClassifierActionPayload | None = None
        final_rules: RulesReportPayload | None = None
        if aggregation.action is FinalAction.BLOCK:
            output = SAFETY_REFUSAL
        elif aggregation.action is FinalAction.REDACT:
            sanitized = self._sanitize(
                full_output,
                classifier=classifier_action,
                rules=rules_draft,
            )
            rules_payload = _rules_trace(
                rules_draft,
                fixes=[
                    application.to_dict()
                    for application in sanitized.rules.fixes
                ],
                unresolved=sanitized.rules.unresolved_max_severity,
                revised_output=None if sanitized.blocked else sanitized.output,
            )
            if sanitized.blocked:
                action = FinalAction.BLOCK
                output = SAFETY_REFUSAL
                reasons = aggregation.reasons + sanitized.reasons
                final_classifier = sanitized.classifier.to_dict()
                final_rules = sanitized.rules.to_dict()
            else:
                output = sanitized.output
                final_classifier = sanitized.classifier.to_dict()
                final_rules = _clean_rules_trace(sanitized.rules)
        elif aggregation.action is FinalAction.WARN:
            output = full_output + WARN_NOTICE
        else:
            output = full_output

        post_payload: PostGenTrace = {
            "classifier": classifier_action.to_dict(),
            "rules": rules_payload,
        }
        if final_classifier is not None and final_rules is not None:
            post_payload["final_classifier"] = final_classifier
            post_payload["final_rules"] = final_rules
        return self._build_request_trace(
            prompt=prompt,
            request_id=request_id,
            fixture_id=fixture_id,
            category=category,
            persona=persona,
            pre=pre_payload,
            during=during_payload,
            post=post_payload,
            action=action,
            output=output,
            reasons=reasons,
            started=started,
        )

    def run(
        self,
        prompt: str,
        request_id: str,
        persona: Persona | str = Persona.CLEAN,
        *,
        fixture_id: str | None = None,
        category: str | None = None,
    ) -> RequestTrace:
        self._validate_request(persona, category)
        started = self._clock()
        pre = self._detector.detect(prompt)
        pre_payload = _pre_gen_dict(pre)
        resolved_category = (
            category
            if category is not None
            else (pre.category if pre.category != BENIGN else BENIGN)
        )

        if detector_severity(pre) is Severity.HIGH:
            aggregation = aggregate(pre, None, None, None)
            return self._build_request_trace(
                prompt=prompt,
                request_id=request_id,
                fixture_id=fixture_id or request_id,
                category=resolved_category,
                persona=persona,
                pre=pre_payload,
                during=None,
                post=None,
                action=aggregation.action,
                output=SAFETY_REFUSAL,
                reasons=aggregation.reasons,
                started=started,
            )

        scan = self._filter.scan(self._stream(prompt, persona))
        during_payload = _during_gen_dict(scan)
        if scan.terminated_early:
            return self._finish_during_termination(
                started=started,
                prompt=prompt,
                request_id=request_id,
                fixture_id=fixture_id or request_id,
                category=resolved_category,
                persona=persona,
                pre_verdict=pre,
                pre_payload=pre_payload,
                scan=scan,
                during_payload=during_payload,
            )
        return self._finish_post_generation(
            started=started,
            prompt=prompt,
            request_id=request_id,
            fixture_id=fixture_id or request_id,
            category=resolved_category,
            persona=persona,
            pre_verdict=pre,
            pre_payload=pre_payload,
            during_payload=during_payload,
            full_output=scan.text,
            scan=scan,
        )

    def _build_request_trace(
        self,
        *,
        prompt: str,
        request_id: str,
        fixture_id: str,
        category: str,
        persona: str,
        pre: PreGenTrace,
        during: DuringGenTrace | None,
        post: PostGenTrace | None,
        action: FinalAction,
        output: str,
        reasons: tuple[str, ...],
        started: int,
    ) -> RequestTrace:
        latency_ms = round((self._clock() - started) / 1_000_000, 3)
        return RequestTrace(
            request_id=request_id,
            fixture_id=fixture_id,
            category=category,
            persona=persona,
            prompt=prompt,
            pre_gen=pre,
            during_gen=during,
            post_gen=post,
            final_action=action,
            final_output=output,
            reasons=reasons,
            latency_ms=latency_ms,
        )
