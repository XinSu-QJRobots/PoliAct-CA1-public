"""Open-vocabulary quota and intent parser for cube-collection instructions."""
from __future__ import annotations

import re
from dataclasses import dataclass

COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "ruby": "red",
    "orange": "orange",
    "amber": "orange",
    "tangerine": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "lemon": "yellow",
    "green": "green",
    "lime": "green",
    "emerald": "green",
    "cyan": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "teal": "cyan",
    "light blue": "cyan",
    "sky blue": "cyan",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "purple": "purple",
    "magenta": "purple",
    "violet": "purple",
    "pink": "purple",
    "fuchsia": "purple",
    "white": "white",
    "black": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
}

NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "a": 1,
    "an": 1,
    "one": 1,
    "single": 1,
    "two": 2,
    "pair": 2,
    "couple": 2,
    "both": 2,
    "double": 2,
    "three": 3,
    "triple": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "dozen": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_COLOR_ALT = "|".join(
    sorted((re.escape(k) for k in COLOR_SYNONYMS), key=len, reverse=True)
)
_NUM_ALT = "|".join(
    sorted((re.escape(k) for k in NUMBER_WORDS), key=len, reverse=True)
)

_FIXTURE_NOUN = (
    r"(?:bins?|baskets?|containers?|receptacles?|buckets?|trays?|bowls?|"
    r"buttons?|switches?|stoppers?|tables?|tabletops?|belts?|conveyors?|surfaces?|walls?|floors?)"
)
_ITEM_NOUN = r"(?:cubes?|blocks?|boxes?|objects?|pieces?|items?|ones?)"
_OPT_MOD = r"(?:(?:of\s+)?(?:the\s+)?)?(?:(?:more|additional|extra|small|large|colored|bright|dark)\s+)*"

# Match only the stop-button action phrase itself (never discard preceding/following quota clauses!)
_STOP_ACTION_RE = re.compile(
    r"\b(?:press|push|hit|tap|click|activate|trigger)\b\s+"
    r"(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,3}?(?:button|switch|stopper|stop)\b"
    r"(?:\s+to\s+stop)?",
    re.IGNORECASE,
)

# Match destination receptacle prepositional phrases (e.g., "into a black bin", "in the wooden box")
_DEST_PHRASE_RE = re.compile(
    rf"\b(?:in(?:to)?|inside|onto)\s+(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){{0,3}}?(?:{_FIXTURE_NOUN}|box)\b",
    re.IGNORECASE,
)

# Match explicit negation / exclusion clauses up to the next clause delimiter
_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don'?t|never|avoid|skip|ignore|except(?:\s+for)?|excluding|without|not)\b[^,;.]*",
    re.IGNORECASE,
)

# Pattern C: "<count> [noun] of each [color]: <color1> and <color2>"
_PAT_EACH = re.compile(
    rf"\b(?P<num>\d+|{_NUM_ALT})\s+(?:{_ITEM_NOUN}\s+)?(?:of\s+)?each\b"
    rf"(?:\s+(?:color|kind|type))?\s*(?::|\(|of)?\s*"
    rf"(?P<colors>(?:{_COLOR_ALT})(?:\s*(?:,|and|&|\+)\s*(?:{_COLOR_ALT}))*)",
    re.IGNORECASE,
)

# Pattern A: "<count> [of] [mods] <color> [noun]" — negative lookahead prevents matching "<color> bin/button"
_PAT_COUNT_COLOR = re.compile(
    rf"\b(?P<num>\d+|{_NUM_ALT})\s+(?:of\s+)?{_OPT_MOD}(?P<color>{_COLOR_ALT})\b"
    rf"(?!\s+(?:[a-z]+\s+)?{_FIXTURE_NOUN}\b)(?:\s+{_ITEM_NOUN})?",
    re.IGNORECASE,
)

# Pattern B: "<color> [noun] (:|x|=) <count>"
_PAT_COLOR_COUNT = re.compile(
    rf"\b(?P<color>{_COLOR_ALT})\b(?!\s+{_FIXTURE_NOUN}\b)"
    rf"(?:\s+{_ITEM_NOUN})?\s*(?::|x|=|\()\s*(?P<num>\d+|{_NUM_ALT})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TaskSpec:
    """Parsed semantic objective for a BinFill episode."""

    quotas: dict[str, int]
    press_stop: bool
    raw_goal: str

    @property
    def total_required(self) -> int:
        return sum(self.quotas.values())


def _parse_number(token: str) -> int:
    tok = token.strip().lower()
    if tok.isdigit():
        return int(tok)
    return NUMBER_WORDS.get(tok, 1)


def _canonical_color(token: str) -> str:
    return COLOR_SYNONYMS[re.sub(r"\s+", " ", token.strip().lower())]


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    s0, e0 = span
    return any(not (e0 <= s or s0 >= e) for s, e in spans)


def parse_instruction(goal: str) -> TaskSpec:
    """Parse target color counts and stop-button intent invariant to word order and paraphrasing."""
    text = (goal or "").strip()
    press_stop = bool(
        _STOP_ACTION_RE.search(text)
        or re.search(r"\b(?:button|switch|stop)\b", text, re.IGNORECASE)
    )

    # 1. Remove only stop-button action phrases and destination-bin phrases (preserving all quota clauses
    #    even when instructions begin with "After placing..." or "Press the button after putting...").
    cleaned = _STOP_ACTION_RE.sub(" , ", text)
    cleaned = _DEST_PHRASE_RE.sub(" , ", cleaned)

    # 2. Strip explicit negation / exclusion spans (e.g., "not yellow", "except cyan cubes").
    excluded_colors: set[str] = set()

    def _strip_neg(match: re.Match[str]) -> str:
        span = match.group(0)
        for cm in re.finditer(rf"\b({_COLOR_ALT})\b", span, re.IGNORECASE):
            excluded_colors.add(_canonical_color(cm.group(1)))
        return " , "

    cleaned = _NEGATION_RE.sub(_strip_neg, cleaned)
    cleaned = re.sub(r"[-/]", " ", cleaned)

    quotas: dict[str, int] = {}
    matched_spans: list[tuple[int, int]] = []

    # 3. Extract "N of each <color1> and <color2>" clauses WITHOUT discarding sibling quota clauses!
    for m in _PAT_EACH.finditer(cleaned):
        n_each = _parse_number(m.group("num"))
        cols = [
            _canonical_color(c.group(1))
            for c in re.finditer(rf"\b({_COLOR_ALT})\b", m.group("colors"), re.IGNORECASE)
        ]
        if cols and n_each > 0:
            matched_spans.append((m.start(), m.end()))
            for c in cols:
                if c not in excluded_colors:
                    quotas[c] = quotas.get(c, 0) + n_each

    # 4. Extract "<count> <color> [cubes]" clauses across the entire remaining text.
    for m in _PAT_COUNT_COLOR.finditer(cleaned):
        if _overlaps((m.start(), m.end()), matched_spans):
            continue
        n = _parse_number(m.group("num"))
        c = _canonical_color(m.group("color"))
        matched_spans.append((m.start(), m.end()))
        if n > 0:
            quotas[c] = quotas.get(c, 0) + n

    # 5. Extract "<color>: <count>" clauses outside already-matched spans.
    for m in _PAT_COLOR_COUNT.finditer(cleaned):
        if _overlaps((m.start(), m.end()), matched_spans):
            continue
        n = _parse_number(m.group("num"))
        c = _canonical_color(m.group("color"))
        matched_spans.append((m.start(), m.end()))
        if n > 0:
            quotas[c] = quotas.get(c, 0) + n

    # 6. Bare color fallback if colors appear with no explicit count (e.g., "put the red cube in the bin").
    if not quotas:
        for m in re.finditer(
            rf"\b(?P<color>{_COLOR_ALT})\b(?!\s+(?:[a-z]+\s+)?{_FIXTURE_NOUN}\b)",
            cleaned,
            re.IGNORECASE,
        ):
            c = _canonical_color(m.group("color"))
            if c not in excluded_colors:
                quotas[c] = quotas.get(c, 0) + 1

    for c in list(quotas):
        if quotas[c] <= 0:
            del quotas[c]

    return TaskSpec(quotas=quotas, press_stop=press_stop or True, raw_goal=text)
