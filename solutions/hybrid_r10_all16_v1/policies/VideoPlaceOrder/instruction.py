"""Open-language instruction parser for ordinal object-placement goals."""
from __future__ import annotations

from dataclasses import dataclass
import re

# Canonical color names plus common synonyms / visual paraphrases.
# Note: lightness modifiers ("dark", "light", "bright", "pale") are NOT mapped here so compound
# colors like "dark blue" or "light green" resolve to their true chromatic hue ("blue", "green").
COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "ruby": "red",
    "green": "green",
    "emerald": "green",
    "lime": "green",
    "olive": "green",
    "mint": "green",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "indigo": "blue",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "amber": "yellow",
    "lemon": "yellow",
    "orange": "orange",
    "tangerine": "orange",
    "coral": "orange",
    "purple": "purple",
    "violet": "purple",
    "lavender": "purple",
    "magenta": "magenta",
    "fuchsia": "magenta",
    "pink": "pink",
    "rose": "pink",
    "cyan": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "teal": "cyan",
    "white": "white",
    "ivory": "white",
    "cream": "white",
    "black": "black",
    "charcoal": "black",
    "ebony": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "brown": "brown",
    "tan": "brown",
    "beige": "brown",
}

ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "initial": 1,
    "1st": 1,
    "one": 1,
    "second": 2,
    "2nd": 2,
    "two": 2,
    "third": 3,
    "3rd": 3,
    "three": 3,
    "fourth": 4,
    "4th": 4,
    "four": 4,
    "fifth": 5,
    "5th": 5,
    "five": 5,
    "sixth": 6,
    "6th": 6,
    "six": 6,
    "seventh": 7,
    "7th": 7,
    "seven": 7,
    "eighth": 8,
    "8th": 8,
    "eight": 8,
    "ninth": 9,
    "9th": 9,
    "nine": 9,
    "tenth": 10,
    "10th": 10,
    "ten": 10,
    "eleventh": 11,
    "11th": 11,
    "twelfth": 12,
    "12th": 12,
    "thirteenth": 13,
    "13th": 13,
    "fourteenth": 14,
    "14th": 14,
    "fifteenth": 15,
    "15th": 15,
    "sixteenth": 16,
    "16th": 16,
    "seventeenth": 17,
    "17th": 17,
    "eighteenth": 18,
    "18th": 18,
    "nineteenth": 19,
    "19th": 19,
    "twentieth": 20,
    "20th": 20,
}

# Negative / from-end ordinal patterns with span matching so negation can be checked locally.
FROM_END_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(?:penultimate|second[- ]to[- ]last|2nd[- ]to[- ]last|second[- ]last|2nd[- ]last|next[- ]to[- ]last)\b"), -2),
    (re.compile(r"\b(?:third[- ]to[- ]last|3rd[- ]to[- ]last|third[- ]last|3rd[- ]last)\b"), -3),
    (re.compile(r"\b(?:fourth[- ]to[- ]last|4th[- ]to[- ]last|fourth[- ]last|4th[- ]last)\b"), -4),
    (re.compile(r"\b(?:fifth[- ]to[- ]last|5th[- ]to[- ]last|fifth[- ]last|5th[- ]last)\b"), -5),
    (re.compile(r"\b(\d+)(?:st|nd|rd|th)?[- ](?:to[- ]last|from[- ](?:the[- ])?last|from[- ](?:the[- ])?end)\b"), 0),
    (re.compile(r"\b([a-z]+)\s+(?:to\s+last|from\s+(?:the\s+)?(?:last|end))\b"), -999),
    (re.compile(r"\b(?:last|final|most[- ]recent|latest)\b"), -1),
]

NEGATION_WORDS = {
    "not", "no", "except", "excluding", "ignore", "ignoring", "avoid", "avoiding",
    "skip", "skipping", "never", "dont", "don't", "neither", "nor",
}
OBJECT_NOUNS = {"cube", "block", "box", "object", "item", "piece"}
TARGET_NOUNS = {
    "target", "ring", "circle", "marker", "spot", "mat", "pad", "goal",
    "position", "location", "place",
}


@dataclass(frozen=True)
class ParsedGoal:
    raw_goal: str
    target_color: str
    ordinal: int  # 1-based positive from start, or negative (-1 = last, -2 = 2nd-to-last, ...)
    excluded_colors: tuple[str, ...] = ()

    def resolve_index(self, count: int) -> int:
        """Convert 1-based positive or negative ordinal into 0-based list index."""
        if count <= 0:
            raise ValueError("Cannot resolve ordinal over empty placement sequence")
        if self.ordinal > 0:
            idx = self.ordinal - 1
            if idx >= count:
                raise IndexError(f"Ordinal {self.ordinal} out of range for {count} placements")
            return idx
        idx = count + self.ordinal
        if idx < 0:
            raise IndexError(f"Ordinal {self.ordinal} out of range for {count} placements")
        return idx


def _clean_text(goal: str) -> str:
    text = goal.lower().strip()
    text = re.sub(r"[()]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _is_negated_prefix(prefix_text: str) -> bool:
    """Check whether the immediately preceding local clause before a mention negates it."""
    # Comma/clause boundaries and positive action transitions stop earlier negations from leaking.
    clause = re.split(
        r"[,;.]|\b(?:but|however|then)\b|\band\s+(?:place|put|move|pick|grasp|set|drop|take|use)\b",
        prefix_text,
    )[-1]
    if re.search(r"\b(?:instead\s+of|rather\s+than)\b(?:\s+\w+){0,4}\s*$", clause):
        return True
    prev_tokens = re.findall(r"[a-z']+", clause)[-5:]
    return any(tok in NEGATION_WORDS for tok in prev_tokens)


def _extract_colors(text: str) -> tuple[str | None, tuple[str, ...]]:
    """Extract positive target cube color while respecting compound modifiers and negation clauses."""
    matches = list(re.finditer(r"[a-z']+", text))
    tokens = [m.group(0) for m in matches]
    positives: list[tuple[int, int, str]] = []
    excluded: list[str] = []

    for i, tok in enumerate(tokens):
        canon = COLOR_SYNONYMS.get(tok)
        if canon is None:
            # Allow standalone "dark" ONLY if immediately modifying an object noun without a hue word.
            if tok == "dark" and i + 1 < len(tokens) and tokens[i + 1] in OBJECT_NOUNS:
                canon = "black"
            else:
                continue

        if _is_negated_prefix(text[: matches[i].start()]):
            if canon not in excluded:
                excluded.append(canon)
            continue

        nxt = tokens[i + 1 : min(len(tokens), i + 3)]
        prev = tokens[max(0, i - 3) : i]
        # Skip colors directly modifying a target-surface noun rather than the manipulated cube.
        if nxt and nxt[0] in TARGET_NOUNS and not any(w in OBJECT_NOUNS for w in nxt):
            continue

        score = 0
        if any(w in OBJECT_NOUNS for w in nxt):
            score += 3
        if any(w in OBJECT_NOUNS for w in prev):
            score += 2
        if any(w in {"place", "put", "move", "pick", "grasp", "set", "drop", "take"} for w in tokens[max(0, i - 4) : i]):
            score += 1
        positives.append((score, -i, canon))

    if positives:
        positives.sort(reverse=True)
        return positives[0][2], tuple(excluded)
    return None, tuple(excluded)


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _extract_ordinal(text: str) -> int | None:
    """Extract 1-based positive or negative (from-end) ordinal while rejecting negated mentions."""
    # Collect all non-overlapping ordinal candidates as (priority, -start, span, value).
    candidates: list[tuple[int, int, tuple[int, int], int]] = []
    claimed_spans: list[tuple[int, int]] = []

    def _add(priority: int, span: tuple[int, int], value: int) -> None:
        if any(_spans_overlap(span, s) for s in claimed_spans):
            return
        claimed_spans.append(span)
        if _is_negated_prefix(text[: span[0]]):
            return
        candidates.append((priority, -span[0], span, value))

    # 1. From-end / compound reverse patterns (matched first so "second to last" isn't split into "second").
    for pat, val in FROM_END_PATTERNS:
        for m in pat.finditer(text):
            if val == 0:
                num = int(m.group(1))
                if num >= 1:
                    _add(4, m.span(), -num)
            elif val == -999:
                word = m.group(1)
                if word in ORDINAL_WORDS:
                    _add(4, m.span(), -ORDINAL_WORDS[word])
            else:
                _add(3, m.span(), val)

    # 2. Explicit numeric ordinals ("1st", "2nd", "3rd", "4th").
    for m in re.finditer(r"\b(\d+)(?:st|nd|rd|th)\b", text):
        num = int(m.group(1))
        if num >= 1:
            _add(3, m.span(), num)

    # 3. Explicit numbered references ("target #3", "target 4", "ring 2").
    for m in re.finditer(r"(?:#|(?:target|spot|ring|marker|placement|number|no\.?)\s+)(\d+)\b", text):
        num = int(m.group(1))
        if num >= 1:
            _add(3, m.span(), num)

    # 4. Lexical ordinals ("first", "second", "third", "fourth", ...).
    context_words = TARGET_NOUNS | {"placement", "time", "visit", "one"}
    tok_matches = list(re.finditer(r"[a-z0-9]+", text))
    tok_list = [m.group(0) for m in tok_matches]
    cardinals = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
    for i, m in enumerate(tok_matches):
        tok = tok_list[i]
        if tok not in ORDINAL_WORDS:
            continue
        window = set(tok_list[max(0, i - 2) : min(len(tok_list), i + 3)])
        if tok in cardinals and not (window & {"target", "ring", "marker", "spot", "number", "placement"}):
            continue
        prio = 3 if (window & context_words) else 1
        _add(prio, m.span(), ORDINAL_WORDS[tok])

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][3]


def parse_goal(goal: str) -> ParsedGoal:
    """Parse an arbitrary natural-language VideoPlaceOrder instruction."""
    text = _clean_text(goal or "")
    color, excluded = _extract_colors(text)
    ordinal = _extract_ordinal(text)
    if color is None:
        raise ValueError(f"Could not extract target cube color from goal: {goal!r}")
    if ordinal is None:
        raise ValueError(f"Could not extract placement ordinal from goal: {goal!r}")
    return ParsedGoal(
        raw_goal=goal,
        target_color=color,
        ordinal=ordinal,
        excluded_colors=excluded,
    )
