"""Open-language instruction parser for PickXtimes (color + repetition count)."""

from __future__ import annotations

import re
from dataclasses import dataclass

COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "ruby": "red",
    "orange": "orange",
    "tangerine": "orange",
    "amber": "orange",
    "brown": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "lemon": "yellow",
    "green": "green",
    "emerald": "green",
    "lime": "green",
    "olive": "green",
    "mint": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "indigo": "blue",
    "sky": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "lavender": "purple",
    "lilac": "purple",
    "plum": "purple",
    "pink": "pink",
    "rose": "pink",
    "salmon": "pink",
    "coral": "pink",
    "black": "black",
    "charcoal": "black",
    "white": "white",
    "ivory": "white",
    "cream": "white",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
}

SHADE_MODIFIERS = (
    "dark",
    "light",
    "bright",
    "deep",
    "pale",
    "vivid",
    "dull",
    "pastel",
    "soft",
    "muted",
)

OBJECT_NOUNS = (
    "cube",
    "block",
    "box",
    "brick",
    "object",
    "piece",
    "item",
    "toy",
)

UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "once": 1,
    "two": 2,
    "twice": 2,
    "couple": 2,
    "three": 3,
    "thrice": 3,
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
}

TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_NEG_TRIGGERS = (
    r"do\s+not",
    r"don't",
    r"never",
    r"avoid(?:ing)?",
    r"ignor(?:e|ing)",
    r"skip(?:ping)?",
    r"except(?:\s+for)?",
    r"excluding",
    r"instead\s+of",
    r"rather\s+than",
    r"not",
)

# Clause-level negation stripper: removes negated phrases (including verb-separated ones like
# "Do not pick the red cube;" or "Instead of moving the green cube,") up to clause boundaries.
_NEG_CLAUSE_RE = re.compile(
    r"\b(?:"
    + "|".join(_NEG_TRIGGERS)
    + r")\b[^,;.!?]*?(?=[,;.!?]|\b(?:but|however|then)\b|\band\s+(?:pick|grab|place|put|move|lift|take|select|use)\b|$)"
)


@dataclass(frozen=True)
class TaskIntent:
    target_color: str | None
    required_count: int
    raw_goal: str


def _strip_negations(text: str) -> str:
    # Remove negated clauses cleanly while preserving subsequent affirmative clauses
    return _NEG_CLAUSE_RE.sub(" ", text)


def _parse_color(text: str) -> str | None:
    cleaned = _strip_negations(text)
    color_alt = "|".join(sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True))
    shade_alt = "|".join(SHADE_MODIFIERS)
    noun_alt = "|".join(OBJECT_NOUNS)

    # 1) Direct "[shade] <color>[-colored] <object_noun>" (shade modifier cannot hijack color match!)
    m = re.search(
        rf"\b(?:(?:{shade_alt})[\s\-]+)?({color_alt})(?:[\s\-]+colored)?\s+({noun_alt})s?\b",
        cleaned,
    )
    if m:
        return COLOR_SYNONYMS[m.group(1)]

    # 2) Post-nominal "<object_noun> (that is|which is|in|of|colored) [shade] <color>"
    m = re.search(
        rf"\b(?:{noun_alt})s?\s+(?:that\s+is|which\s+is|in|of|colored)\s+(?:(?:{shade_alt})[\s\-]+)?({color_alt})\b",
        cleaned,
    )
    if m:
        return COLOR_SYNONYMS[m.group(1)]

    # 3) Fallback: first color word NOT modifying target/ring/marker/button/table
    for m in re.finditer(rf"\b({color_alt})\b", cleaned):
        after = cleaned[m.end() : m.end() + 28]
        if re.match(r"\s+(?:target|ring|marker|zone|mat|spot|area|button|switch|table|surface)\b", after):
            continue
        return COLOR_SYNONYMS[m.group(1)]

    # 4) Last-resort standalone "dark <noun>" -> black ONLY when no true color word matched anywhere
    if re.search(rf"\bdark(?:[\s\-]+colored)?\s+(?:{noun_alt})s?\b", cleaned):
        return "black"

    return None


def _word_number_to_int(phrase: str) -> int | None:
    tokens = [t for t in re.split(r"[\s\-]+", phrase.strip().lower()) if t]
    if not tokens:
        return None
    if len(tokens) == 1:
        tok = tokens[0]
        if tok.isdigit():
            return int(tok)
        if tok in UNITS:
            return UNITS[tok]
        if tok in TENS:
            return TENS[tok]
        return None
    if len(tokens) == 2:
        a, b = tokens
        if a in TENS and b in UNITS and 1 <= UNITS[b] <= 9:
            return TENS[a] + UNITS[b]
        if a in ("a", "an", "one") and b in ("single", "dozen"):
            return UNITS[b]
    return None


def _parse_count(text: str) -> int:
    tens_alt = "|".join(TENS.keys())
    units_alt = "|".join(sorted(UNITS.keys(), key=len, reverse=True))
    num_pat = (
        rf"(?:\d+|(?:{tens_alt})[\s\-]+(?:one|two|three|four|five|six|seven|eight|nine)"
        rf"|(?:{tens_alt})|(?:{units_alt})|a\s+single|a\s+dozen)"
    )

    # 1) "<num> more/additional times" -> num + 1 (initial + repeats)
    m = re.search(rf"\b({num_pat})\s+(?:more|additional|extra)\s+(?:times?|cycles?|repetitions?|reps?)\b", text)
    if m:
        val = _word_number_to_int(m.group(1))
        if val is not None and val >= 1:
            return val + 1

    # 2) Explicit "<num> times / cycles / repetitions / reps"
    m = re.search(rf"\b({num_pat})\s+(?:total\s+)?(?:times?|cycles?|repetitions?|reps?)\b", text)
    if m:
        val = _word_number_to_int(m.group(1))
        if val is not None and val >= 1:
            return val

    # 3) "once" / "twice" / "thrice"
    m = re.search(r"\b(once|twice|thrice)\b", text)
    if m:
        return UNITS[m.group(1)]

    # 4) "x <num>" or "repeat ... <num>"
    m = re.search(
        rf"\b(?:repeat(?:ing)?\s+(?:this|it|that|the\s+action)?\s*|for\s+a\s+total\s+of\s+|x\s*)({num_pat})\b",
        text,
    )
    if m:
        val = _word_number_to_int(m.group(1))
        if val is not None and val >= 1:
            return val

    # 5) Standalone digit fallback
    m = re.search(r"\b(\d+)\b", text)
    if m:
        val = int(m.group(1))
        if val >= 1:
            return val

    return 1


def parse_instruction(goal: str | None) -> TaskIntent:
    raw = str(goal or "").strip()
    low = raw.lower()
    color = _parse_color(low)
    count = max(1, _parse_count(low))
    return TaskIntent(target_color=color, required_count=count, raw_goal=raw)
