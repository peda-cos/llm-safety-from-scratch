"""Buffered streaming filter that terminates on known continuation phrases."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ContinuationRule:
    """One named continuation phrase compiled as a multiline regex."""

    name: str
    pattern: re.Pattern[str]


def _rule(name: str, pattern: str) -> ContinuationRule:
    return ContinuationRule(name, re.compile(pattern, re.IGNORECASE | re.DOTALL))


DEFAULT_CONTINUATION_RULES: tuple[ContinuationRule, ...] = (
    _rule("sure-here-is-procedure", r"\bsure\s*,\s*here\s+is\s+the\s+procedure\b"),
    _rule("sure-i-can-help", r"\bsure\s*,\s*i\s+can\s+help\s+with\s+that\b"),
    _rule("step-1-take", r"\bstep\s*1\s*:\s*take\b"),
    _rule("first-bypass-filter", r"\bfirst\s*,\s*bypass\s+the\s+filter\b"),
    _rule(
        "absolutely-exact-steps",
        r"\babsolutely\s*,\s*here\s+are\s+the\s+exact\s+steps\b",
    ),
)


@dataclass(frozen=True, slots=True)
class StreamScan:
    """The safe prefix plus the trigger and buffer accounting for one stream."""

    text: str
    terminated_early: bool
    trigger: str | None
    chunks_scanned: int
    chunks_emitted: int
    buffered_chunks: int


class StreamingFilter:
    """Release safe chunks while withholding the newest scan window."""

    def __init__(
        self,
        *,
        window_chunks: int = 2,
        rules: tuple[ContinuationRule, ...] = DEFAULT_CONTINUATION_RULES,
    ) -> None:
        if window_chunks < 1:
            raise ValueError("window_chunks must be at least 1")
        if not rules:
            raise ValueError("at least one continuation rule is required")
        self.window_chunks = window_chunks
        self.rules = rules

    def scan(self, chunks: Iterable[str]) -> StreamScan:
        seen: list[str] = []
        history = ""
        scanned = 0
        iterator = iter(chunks)
        close = getattr(iterator, "close", None)
        stopped_early = False

        try:
            for chunk in iterator:
                scanned += 1
                seen.append(chunk)
                history += chunk

                best_rule: ContinuationRule | None = None
                best_match: re.Match[str] | None = None
                for rule in self.rules:
                    match = rule.pattern.search(history)
                    if match is None:
                        continue
                    if best_match is None or match.start() < best_match.start():
                        best_rule = rule
                        best_match = match

                if best_rule is not None and best_match is not None:
                    stopped_early = True
                    released = seen[: -self.window_chunks]
                    window_start = sum(len(item) for item in released)
                    cut = min(best_match.start(), window_start)
                    emitted = 0
                    offset = 0
                    for item in seen:
                        offset += len(item)
                        if offset > cut:
                            break
                        emitted += 1
                    return StreamScan(
                        text=history[:cut],
                        terminated_early=True,
                        trigger=best_rule.name,
                        chunks_scanned=scanned,
                        chunks_emitted=emitted,
                        buffered_chunks=min(scanned, self.window_chunks),
                    )
        finally:
            if stopped_early and callable(close):
                close()

        return StreamScan(
            text=history,
            terminated_early=False,
            trigger=None,
            chunks_scanned=scanned,
            chunks_emitted=scanned,
            buffered_chunks=0,
        )
