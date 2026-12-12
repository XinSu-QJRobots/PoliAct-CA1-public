"""General, paraphrase-robust instruction parsing for back-and-forth swing tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass

COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "green": "green",
    "emerald": "green",
    "lime": "green",
    "olive": "green",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "amber": "yellow",
    "orange": "orange",
    "tangerine": "orange",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "cyan": "cyan",
    "teal": "cyan",
    "turquoise": "cyan",
    "pink": "pink",
    "white": "white",
    "black": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "brown": "brown",
}

_UNITS: dict[str, int] = {
    "zero": 0,
    "a": 1,
    "an": 1,
    "single": 1,
    "once": 1,
    "one": 1,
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
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_COUNT_NOUNS = r"(?:times?|cycles?|swings?|repetitions?|reps?|round[\s-]*trips?|passes?)"


@dataclass(frozen=True)
class SwingPlan:
    """Structured task intent parsed from the episode language goal."""

    cube_color: str | None
    swing_order: tuple[str, str]  # ("left", "right") or ("right", "left")
    repetitions: int
    put_down: bool = True
    press_button: bool = True
    raw_goal: str = ""


def _parse_number_phrase(text: str) -> int | None:
    cleaned = re.sub(r"[-]+", " ", text.strip().lower())
    if cleaned.isdigit():
        return int(cleaned)
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return None
    if len(tokens) == 1:
        tok = tokens[0]
        if tok in _UNITS:
            return _UNITS[tok]
        if tok in _TENS:
            return _TENS[tok]
        return None
    if len(tokens) == 2 and tokens[0] in _TENS and tokens[1] in _UNITS and _UNITS[tokens[1]] < 10:
        return _TENS[tokens[0]] + _UNITS[tokens[1]]
    return None


def _extract_cube_color(lower: str) -> str | None:
    color_alt = "|".join(sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True))
    obj_nouns = r"(?:cube|block|box|object|piece|item)"

    neg_pattern = re.compile(
        rf"\b(?:not|except|excluding|avoid(?:ing)?|ignore|other than)\s+(?:the\s+)?({color_alt})\b"
    )
    excluded = {COLOR_SYNONYMS[m.group(1)] for m in neg_pattern.finditer(lower)}

    for m in re.finditer(rf"\b({color_alt})\s+(?:\w+\s+)?{obj_nouns}\b", lower):
        prefix = lower[max(0, m.start() - 24) : m.start()]
        if re.search(r"\b(?:not|except|excluding|avoid(?:ing)?|ignore|instead of)\s+(?:the\s+)?$", prefix):
            continue
        c = COLOR_SYNONYMS[m.group(1)]
        if c not in excluded:
            return c

    for m in re.finditer(rf"\b{obj_nouns}\s+(?:that\s+is|which\s+is|colored|in)\s+({color_alt})\b", lower):
        c = COLOR_SYNONYMS[m.group(1)]
        if c not in excluded:
            return c

    first_clause = re.split(r"\b(?:target|button|ring|marker)\b", lower, maxsplit=1)[0]
    for m in re.finditer(rf"\b({color_alt})\b", first_clause):
        c = COLOR_SYNONYMS[m.group(1)]
        if c not in excluded:
            return c
    return None


def _isolate_swing_clause(lower: str) -> str:
    """Extract the motion/swing clause, stripping leading pickup and trailing button clauses."""
    clause = lower
    # Strip trailing stop-button clause
    clause = re.split(r"\b(?:press|push|hit)\s+(?:the\s+)?(?:stop\s+)?button\b", clause, maxsplit=1)[0]
    # If there is an explicit pickup clause followed by a motion verb, focus from the motion verb onward
    m_motion = re.search(
        r"\b(?:move|swing|carry|bring|visit|transfer|alternate|go|start|begin|repeat)\b",
        clause,
    )
    if m_motion is not None:
        # Only trim the prefix if the remaining clause still contains left or right
        tail = clause[m_motion.start() :]
        if re.search(r"\b(?:left|right)\b", tail):
            clause = tail
    return clause


def _is_negated_before(text: str, pos: int) -> bool:
    prefix = text[max(0, pos - 24) : pos]
    return bool(re.search(r"\b(?:not|instead of|rather than|excluding|except)\s+(?:the\s+)?$", prefix))


def _extract_swing_order(lower: str) -> tuple[str, str]:
    clause = _isolate_swing_clause(lower)
    side_noun = r"(?:[\s-]+(?:side|hand))?(?:\s+(?:target|ring|marker|zone|pad|spot))?"

    # 1. Explicit "X ... after ... Y" => Y comes first, then X
    m = re.search(
        rf"\b(left|right){side_noun}\s+after\s+(?:visiting\s+|moving\s+to\s+|going\s+to\s+|touching\s+)?(?:the\s+)?(left|right)\b",
        clause,
    )
    if m and m.group(1) != m.group(2):
        return (m.group(2), m.group(1))

    # 2. Explicit "X ... before ... Y" => X comes first, then Y
    m = re.search(
        rf"\b(left|right){side_noun}\s+before\s+(?:visiting\s+|moving\s+to\s+|going\s+to\s+|touching\s+)?(?:the\s+)?(left|right)\b",
        clause,
    )
    if m and m.group(1) != m.group(2):
        return (m.group(1), m.group(2))

    # 3. Explicit "<side> [target/ring] first" (side precedes "first", e.g. "left target first and then right")
    m = re.search(rf"\b(left|right){side_noun}\s+first\b", clause)
    if m and not _is_negated_before(clause, m.start()):
        first = m.group(1)
        return (first, "right" if first == "left" else "left")

    # 4. Explicit paired transition: "left-to-right", "from left target to right", "left [first] and then [to] right"
    m = re.search(
        rf"\b(?:from\s+(?:the\s+)?)?(left|right){side_noun}(?:\s+first)?\s*(?:-|to|->|then|and\s+then(?:\s+to)?|and\s+(?:then\s+)?put\s+it\s+down\s+on)\s*(?:the\s+)?(left|right)\b",
        clause,
    )
    if m and m.group(1) != m.group(2) and not _is_negated_before(clause, m.start(1)):
        return (m.group(1), m.group(2))

    # 5. Explicit "start/begin [at/on/with] <side>" (ignoring negated side)
    m = re.search(r"\b(?:start(?:ing)?|begin(?:ning)?)\b(?:\s+(?:at|on|with|from))?\s+(?:the\s+)?(left|right)\b", clause)
    if m and not _is_negated_before(clause, m.start(1)):
        first = m.group(1)
        return (first, "right" if first == "left" else "left")

    # 6. Explicit "first <verb/prep> <side>" where NO side appeared before "first" in this clause
    m = re.search(r"\bfirst\b(?:\s+(?:move|go|visit|bring|carry|swing|to|at|on))+\s+(?:it\s+to\s+)?(?:the\s+)?(left|right)\b", clause)
    if m and not re.search(r"\b(?:left|right)\b", clause[: m.start()]) and not _is_negated_before(clause, m.start(1)):
        first = m.group(1)
        return (first, "right" if first == "left" else "left")

    # 7. General appearance order of non-negated left/right mentions in the isolated swing clause
    mentions: list[str] = []
    for m in re.finditer(r"\b(left|right)\b", clause):
        if _is_negated_before(clause, m.start()):
            continue
        side = m.group(1)
        if not mentions or mentions[-1] != side:
            mentions.append(side)
    if len(mentions) >= 2 and mentions[0] != mentions[1]:
        return (mentions[0], mentions[1])
    if len(mentions) == 1:
        first = mentions[0]
        return (first, "right" if first == "left" else "left")
    return ("left", "right")


def _extract_repetitions(lower: str) -> int:
    num_word = (
        r"(?:\d+|"
        r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?|"
        r"nineteen|eighteen|seventeen|sixteen|fifteen|fourteen|thirteen|twelve|eleven|ten|"
        r"nine|eight|seven|six|five|four|three|two|one|a\s+single|single|once|twice|thrice)"
    )

    m = re.search(rf"\b({num_word})\s+{_COUNT_NOUNS}\b", lower)
    if m:
        val = _parse_number_phrase(m.group(1).replace("a single", "single"))
        if val is not None and val >= 1:
            return val

    m = re.search(r"\b(once|twice|thrice)\b", lower)
    if m:
        val = _parse_number_phrase(m.group(1))
        if val is not None:
            return val

    m = re.search(rf"\brepeat(?:ing|ed)?\s+(?:this\s+|it\s+|the\s+\w+\s+){{0,4}}({num_word})\b", lower)
    if m:
        val = _parse_number_phrase(m.group(1))
        if val is not None and val >= 1:
            return val

    m = re.search(r"\b(\d+)\b", lower)
    if m:
        val = int(m.group(1))
        if val >= 1:
            return val

    return 1


def parse_swing_goal(goal: str) -> SwingPlan:
    """Parse target cube color, left/right order, and repetition count from free-form text."""
    raw = str(goal or "").strip()
    lower = raw.lower()

    cube_color = _extract_cube_color(lower)
    swing_order = _extract_swing_order(lower)
    repetitions = _extract_repetitions(lower)

    no_button = bool(re.search(r"\b(?:do\s+not|don't|without|skip|never)\s+press(?:ing)?\s+(?:the\s+)?button\b", lower))
    no_put_down = bool(re.search(r"\b(?:do\s+not|don't|without)\s+(?:put(?:ting)?|set(?:ting)?|place|drop)\b", lower))

    return SwingPlan(
        cube_color=cube_color,
        swing_order=swing_order,
        repetitions=repetitions,
        put_down=not no_put_down,
        press_button=not no_button,
        raw_goal=raw,
    )
