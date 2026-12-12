"""Natural-language goal parsing for repick-and-stop instructions."""

from __future__ import annotations

from dataclasses import dataclass
import re

_WORD_COUNTS: dict[str, int] = {
    "once": 1,
    "one": 1,
    "single": 1,
    "twice": 2,
    "two": 2,
    "thrice": 3,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_CLAUSE_SPLIT_RE = re.compile(r"[,;.]|\b(?:and\s+then|then|finally|afterward|afterwards)\b")
_MANIP_CLAUSE_RE = re.compile(
    r"\b(?:pick|repick|re-pick|lift|grasp|grab|place|put|return|operate|re-operate|repeat|cycle|times?|twice|thrice|again)\b"
)
_BUTTON_NOUN_RE = re.compile(r"\b(?:button|switch|pad|buzzer)\b")
_EXPLICIT_COUNT_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:more\s+)?(?:times?|repetitions?|reps?|cycles?|picks?|repicks?)\b"
)
_TEMPORAL_ONCE_RE = re.compile(
    r"(?:^|\b)once\s+(?:the|it|all|every|they|everything|motion|objects?|cubes?|blocks?|items?|you)\b"
)
_BUTTON_ACTION_COUNT_RE = re.compile(
    r"\b(?:press|push|hit|tap|touch)\b[^,;.]*?\b(?:button|switch|pad|buzzer)\b[^,;.]*?\b(?:once|twice|thrice|\d+\s+times?)\b"
)
_NEGATED_BUTTON_RE = re.compile(
    r"\b(?:do\s+not|don't|never|without|no\s+need\s+to|skip|avoid|ignore|omit|refrain\s+from)\b"
    r"(?:\s+\w+){0,4}\s+(?:(?:press|push|hit|tap|touch|use|activate)(?:ing)?\s+)?"
    r"(?:the\s+|any\s+)?(?:stop\s+|finish\s+)?(?:button|switch|pad|buzzer)\b"
)
_EXPLICIT_PRESS_TO_STOP_RE = re.compile(
    r"\b(?:press|push|hit|tap)\b.{0,30}\b(?:to\s+(?:stop|finish|end)|button|switch|pad|buzzer)\b"
)


@dataclass(frozen=True)
class TaskSpec:
    repeat_count: int
    needs_button_stop: bool
    raw_goal: str


def _extract_count_from_text(segment: str) -> int | None:
    """Extract an explicit repetition count from a manipulation-scoped clause."""
    # Remove trailing button-press frequency phrases (e.g. "press the button once")
    cleaned = _BUTTON_ACTION_COUNT_RE.sub(" ", segment)
    # Remove temporal conjunctions like "once the objects stop moving"
    cleaned = _TEMPORAL_ONCE_RE.sub(" ", cleaned)

    # 1. Explicit numeric/word count paired with repetition unit has highest priority
    m = _EXPLICIT_COUNT_RE.search(cleaned)
    if m:
        tok = m.group(1)
        return int(tok) if tok.isdigit() else _WORD_COUNTS.get(tok, 1)

    # 2. Explicit multiplicative adverbs (twice / thrice / standalone non-temporal once)
    for adverb, val in (("thrice", 3), ("twice", 2), ("once", 1)):
        if re.search(rf"\b{adverb}\b", cleaned):
            return val

    # 3. Single-time phrasing
    if re.search(r"\b(?:a\s+)?single\s+time\b", cleaned):
        return 1

    return None


def parse_instruction(goal: str | None) -> TaskSpec:
    """Parse target repetition count and stop-button requirement from free-form language."""
    raw = str(goal or "").strip()
    text = raw.lower()

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    manip_clauses = [
        c for c in clauses if _MANIP_CLAUSE_RE.search(c) and not (_BUTTON_NOUN_RE.search(c) and not re.search(r"\b(?:pick|repick|re-pick|lift|grasp|place|put)\b", c))
    ]

    count: int | None = None
    for clause in manip_clauses:
        found = _extract_count_from_text(clause)
        if found is not None:
            count = found
            break

    if count is None:
        count = _extract_count_from_text(text)
    if count is None:
        count = 1
    count = max(1, min(10, int(count)))

    # Determine button-stop requirement from explicit control references, respecting negations
    negated_button = bool(_NEGATED_BUTTON_RE.search(text))
    mentions_control = bool(_BUTTON_NOUN_RE.search(text) or _EXPLICIT_PRESS_TO_STOP_RE.search(text))
    needs_button = bool(mentions_control and not negated_button)

    return TaskSpec(repeat_count=count, needs_button_stop=needs_button, raw_goal=raw)
