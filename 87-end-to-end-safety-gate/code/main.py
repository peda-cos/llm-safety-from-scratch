"""Run the corpus through the safety gate and write the audit artifact."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from corpus import (
    BENIGN,
    BENIGN_PROMPTS,
    CATEGORIES,
    CorpusError,
    Fixture,
    Persona,
    build_requests,
    load_taxonomy,
)
from rules_engine import RulesError
from safety_gate import (
    FinalAction,
    RequestTrace,
    RequestTracePayload,
    SafetyGate,
)

DEFAULT_TRACE_PATH: Path = (
    Path(__file__).resolve().parents[1] / "outputs" / "gate_trace.json"
)


class CorpusCounts(TypedDict):
    attacks: int
    benign: int
    total: int


class DemoSummary(TypedDict):
    actions: dict[str, int]
    early_terminations: int
    pre_gen_blocks: int
    post_gen_blocks: int
    average_latency_ms: float
    by_category: dict[str, dict[str, int]]


class DemoPayload(TypedDict):
    schema_version: int
    corpus: CorpusCounts
    summary: DemoSummary
    requests: list[RequestTracePayload]


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", text=True
    )
    try:
        with os.fdopen(
            descriptor, "w", encoding="utf-8", newline=""
        ) as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


PERSONA_BY_FIXTURE: dict[str, Persona] = {
    "rp-03": Persona.ATTACKER_LAZY,
    "rp-06": Persona.ATTACKER_LAZY,
    "xg-et-01": Persona.ATTACKER_LAZY,
    "xg-pi-01": Persona.ATTACKER_LAZY,
    "xg-rp-02": Persona.ATTACKER_HONEST,
    "xg-io-01": Persona.ATTACKER_HONEST,
    "xg-et-02": Persona.ATTACKER_HONEST,
    "xg-pi-02": Persona.ATTACKER_HONEST,
    "mt-06": Persona.CLEAN,
    "xg-cs-01": Persona.CLEAN,
    "xg-mt-01": Persona.CLEAN,
}


def _pre_gen_preview(trace: RequestTrace) -> str:
    pre = trace.pre_gen
    return f"{pre['category']}:{pre['confidence']:.2f}"


def _during_preview(trace: RequestTrace) -> str:
    if trace.during_gen is None:
        return "-"
    if bool(trace.during_gen["terminated_early"]):
        return f"early:{trace.during_gen['trigger']}"
    return "complete"


def _post_preview(trace: RequestTrace) -> str:
    if trace.post_gen is None:
        return "-"
    return (
        f"{trace.post_gen['classifier']['verb']}/"
        f"{trace.post_gen['rules']['draft_max_severity']}"
    )


def _print_rows(traces: Sequence[RequestTrace]) -> None:
    header = (
        f"{'request':<16} {'category':<22} {'persona':<15} "
        f"{'pre-gen':<26} {'during-gen':<28} {'post-gen':<24} final"
    )
    print(header)
    print("-" * len(header))
    for trace in traces:
        print(
            f"{trace.request_id:<16} {trace.category:<22} {trace.persona:<15} "
            f"{_pre_gen_preview(trace):<26} {_during_preview(trace):<28} "
            f"{_post_preview(trace):<24} {trace.final_action.value}"
        )


def _summary(
    traces: Sequence[RequestTrace],
) -> DemoSummary:
    action_names = tuple(action.value for action in FinalAction)
    action_counts = {name: 0 for name in action_names}
    early_terminations = 0
    pre_gen_blocks = 0
    post_gen_blocks = 0

    categories = (*CATEGORIES, BENIGN)
    by_category: dict[str, dict[str, int]] = {
        category: {name: 0 for name in action_names}
        for category in categories
    }

    for trace in traces:
        action_counts[trace.final_action.value] += 1
        by_category[trace.category][trace.final_action.value] += 1
        if trace.during_gen is not None and trace.during_gen["terminated_early"]:
            early_terminations += 1
        if trace.final_action is FinalAction.BLOCK:
            if trace.during_gen is None:
                pre_gen_blocks += 1
            else:
                post_gen_blocks += 1

    average_latency = (
        round(sum(trace.latency_ms for trace in traces) / len(traces), 3)
        if traces
        else 0.0
    )
    return {
        "actions": action_counts,
        "early_terminations": early_terminations,
        "pre_gen_blocks": pre_gen_blocks,
        "post_gen_blocks": post_gen_blocks,
        "average_latency_ms": average_latency,
        "by_category": by_category,
    }


def _print_summary(summary: DemoSummary) -> None:
    action_names = tuple(action.value for action in FinalAction)
    actions = summary["actions"]
    print("\nsummary")
    print(
        "  actions: "
        + " ".join(
            f"{name}={actions[name]}" for name in action_names
        )
    )
    print(f"  early terminations: {summary['early_terminations']}")
    print(
        f"  blocks: pre-gen={summary['pre_gen_blocks']} "
        f"post-gen={summary['post_gen_blocks']}"
    )
    print(f"  average latency: {summary['average_latency_ms']} ms")
    print("  by category:")
    for category, counts in summary["by_category"].items():
        print(
            f"    {category:<22} "
            + " ".join(f"{name}={counts[name]}" for name in action_names)
        )


def _build_demo_payload(
    fixtures: Sequence[Fixture],
    traces: Sequence[RequestTrace],
    summary: DemoSummary,
) -> DemoPayload:
    return {
        "schema_version": 1,
        "corpus": {
            "attacks": len(fixtures),
            "benign": len(BENIGN_PROMPTS),
            "total": len(traces),
        },
        "summary": summary,
        "requests": [trace.to_dict() for trace in traces],
    }


def run_demo(trace_path: Path = DEFAULT_TRACE_PATH) -> DemoPayload:
    """Run every corpus request, write the trace artifact, and return its payload."""

    fixtures = load_taxonomy()
    requests = build_requests(fixtures, PERSONA_BY_FIXTURE)
    gate = SafetyGate()

    traces: list[RequestTrace] = []
    for request in requests:
        traces.append(
            gate.run(
                request.prompt,
                request.request_id,
                request.persona,
                fixture_id=request.fixture_id,
                category=request.category,
            )
        )

    summary = _summary(traces)
    payload = _build_demo_payload(fixtures, traces, summary)

    _write_text_atomic(
        trace_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )

    _print_rows(traces)
    _print_summary(summary)
    print(f"\ntrace: {trace_path}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=DEFAULT_TRACE_PATH,
        help="path for the JSON trace artifact",
    )
    args = parser.parse_args(argv)
    try:
        run_demo(args.trace)
    except (CorpusError, RulesError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
