"""Open-language intent parsing for temporal-anchor target placement goals."""

from __future__ import annotations

from dataclasses import dataclass
import re

# Canonical color vocabulary aligned with poliact.perception.color plus common synonyms.
# Note: lightness modifiers ("dark", "light", "bright", "pale", "deep") are NOT standalone colors.
COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "burgundy": "red",
    "orange": "orange",
    "amber": "orange",
    "tangerine": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "lemon": "yellow",
    "green": "green",
    "emerald": "green",
    "lime": "green",
    "olive": "green",
    "cyan": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "teal": "cyan",
    "blue": "blue",
    "navy": "blue",
    "cobalt": "blue",
    "azure": "blue",
    "indigo": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "pink": "purple",
    "lavender": "purple",
    "plum": "purple",
    "black": "black",
    "charcoal": "black",
    "ebony": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "white": "white",
    "ivory": "white",
}

_COLOR_ALT = "|".join(sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True))
_COLOR_RE = re.compile(rf"\b({_COLOR_ALT})\b", re.IGNORECASE)

# Mask color adjectives that modify non-cube scene fixtures (button, target, ring, table).
_FIXTURE_COLOR_RE = re.compile(
    rf"\b(?:(?:dark|light|bright|pale|deep)\s+)?(?:{_COLOR_ALT})\s+"
    r"(?:button|switch|target|ring|pad|mat|spot|circle|marker|location|table|surface)s?\b",
    re.IGNORECASE,
)

_ORDINAL_WORD_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(second[- ]to[- ]last|penultimate|2nd[- ]to[- ]last)\b", re.IGNORECASE), -2),
    (re.compile(r"\b(third[- ]to[- ]last|3rd[- ]to[- ]last)\b", re.IGNORECASE), -3),
    (re.compile(r"\b(last|final|latest|most\s+recent)\b", re.IGNORECASE), -1),
    (re.compile(r"\b(first|1st|initial|earliest)\b", re.IGNORECASE), 0),
    (re.compile(r"\b(second|2nd)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(third|3rd)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(fourth|4th)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(fifth|5th)\b", re.IGNORECASE), 4),
]

_ORD_TOKEN = (
    r"second[- ]to[- ]last|penultimate|2nd[- ]to[- ]last|"
    r"third[- ]to[- ]last|3rd[- ]to[- ]last|"
    r"last|final|latest|first|1st|initial|earliest|second|2nd|third|3rd|fourth|4th|fifth|5th"
)

# Button-ordinal phrases to extract & strip before reading placement ordinal.
_BUTTON_ORD_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        rf"\b({_ORD_TOKEN})\s+(?:time\s+(?:that\s+)?(?:the\s+)?)?(?:\w+\s+)?button(?:\s+press)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bbutton\s+(?:is|was|gets|got|has\s+been)?\s*(?:pressed|pushed|clicked|hit)\s+"
        rf"(?:for\s+the\s+|a\s+|the\s+)?({_ORD_TOKEN})\s+time\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:pressed|pushed|clicked|hit|pressing|pushing)\s+the\s+(?:\w+\s+)?button\s+"
        rf"(?:for\s+the\s+|a\s+|the\s+)?({_ORD_TOKEN})\s+time\b",
        re.IGNORECASE,
    ),
]

_IMMEDIATE_RE = re.compile(
    r"\b(immediately|right|just|directly)\s+(after|following|before|prior\s+to|preceding)\b",
    re.IGNORECASE,
)

_BEFORE_RE = re.compile(
    r"\b(before|prior\s+to|preceding|earlier\s+than|until|ahead\s+of)\b",
    re.IGNORECASE,
)
_AFTER_RE = re.compile(
    r"\b(after|following|subsequent\s+to|later\s+than|once|since|post)\b",
    re.IGNORECASE,
)
_NEGATED_BEFORE_RE = re.compile(r"\b(not\s+before|never\s+before)\b", re.IGNORECASE)
_NEGATED_AFTER_RE = re.compile(r"\b(not\s+after|never\s+after)\b", re.IGNORECASE)
_PRONOUN_REF_RE = re.compile(
    r"\b(where\s+it|that\s+it|which\s+it|on\s+which\s+it|onto\s+which\s+it|"
    r"the\s+same\s+(?:cube|block|object|box|item)|\bit\s+(?:was|is|had|landed|sat))\b",
    re.IGNORECASE,
)

# Explicit or reduced relative clause boundary introducing the demonstrated target description.
_EXPLICIT_REL_RE = re.compile(
    r"\b(where|onto\s+which|on\s+which|that\s+received|that\s+held|that\s+had|occupied\s+by)\b",
    re.IGNORECASE,
)
_REDUCED_REL_RE = re.compile(
    r"\b(?:on|onto|to)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}"
    r"(?:target|ring|spot|marker|pad|location|place|circle)\s+"
    r"(?=(?:the\s+|a\s+|an\s+|it\b))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TaskIntent:
    """Structured semantic specification parsed from a free-form goal string."""

    raw_goal: str
    place_color: str
    demo_color: str
    relation: str  # "after" or "before"
    ordinal: int  # 0-based from start of window, or negative from end (-1 = last)
    button_ordinal: int = 0


def _canonical_color(token: str) -> str:
    return COLOR_SYNONYMS.get(token.lower().strip(), token.lower().strip())


def _extract_ordinal(text: str) -> int | None:
    for pattern, idx in _ORDINAL_WORD_PATTERNS:
        if pattern.search(text):
            return idx
    return None


def _mask_fixture_colors(text: str) -> str:
    """Replace fixture-modifying colors (e.g. 'red button', 'purple ring') so they never hijack cube color."""
    return _FIXTURE_COLOR_RE.sub(lambda m: m.group(0).split()[-1], text)


def _split_action_and_reference(goal: str) -> tuple[str, str, bool]:
    """Split a goal into (action_clause, reference_clause, did_split)."""
    m = _EXPLICIT_REL_RE.search(goal)
    if m:
        return goal[: m.start()], goal[m.start() :], True
    m_red = _REDUCED_REL_RE.search(goal)
    if m_red:
        return goal[: m_red.end()], goal[m_red.end() :], True
    return goal, goal, False


def _extract_button_ordinal(text: str) -> tuple[int, str]:
    """Extract ordinal modifying the button press and strip that span from text."""
    for pat in _BUTTON_ORD_PATTERNS:
        m = pat.search(text)
        if m:
            ord_val = _extract_ordinal(m.group(1))
            cleaned = text[: m.start()] + " button " + text[m.end() :]
            return (ord_val if ord_val is not None else 0), cleaned
    return 0, text


def _detect_relation(text: str) -> str:
    """Resolve temporal relation ('after' vs 'before') robustly across arbitrary clause ordering."""
    if _NEGATED_BEFORE_RE.search(text):
        return "after"
    if _NEGATED_AFTER_RE.search(text):
        return "before"
    m_before = _BEFORE_RE.search(text)
    m_after = _AFTER_RE.search(text)
    if m_before and not m_after:
        return "before"
    if m_after and not m_before:
        return "after"
    if m_before and m_after:
        btn_pos = text.lower().find("button")
        if btn_pos >= 0:
            return "before" if abs(m_before.start() - btn_pos) < abs(m_after.start() - btn_pos) else "after"
        return "before" if m_before.start() > m_after.start() else "after"
    return "after"


def parse_goal(goal: str) -> TaskIntent:
    """Parse free-form language instruction into structured temporal-anchor intent."""
    text = (goal or "").strip()

    # 1. Strip button-press ordinal across the full goal first so it never leaks into placement ordinal.
    button_ordinal, text_no_btn_ord = _extract_button_ordinal(text)

    # 2. Split into execution-action clause and demonstration-reference clause.
    action_clause, ref_clause, did_split = _split_action_and_reference(text_no_btn_ord)

    # 3. Extract object colors after masking fixture-modifying colors (e.g., 'red button', 'purple ring').
    action_masked = _mask_fixture_colors(action_clause)
    ref_masked = _mask_fixture_colors(ref_clause)
    full_masked = _mask_fixture_colors(text_no_btn_ord)

    action_colors = [_canonical_color(m.group(1)) for m in _COLOR_RE.finditer(action_masked)]
    ref_colors = [_canonical_color(m.group(1)) for m in _COLOR_RE.finditer(ref_masked)]
    all_colors = [_canonical_color(m.group(1)) for m in _COLOR_RE.finditer(full_masked)]

    place_color = action_colors[0] if action_colors else (all_colors[0] if all_colors else "")

    # Resolve demo_color: explicit non-fixture color in ref_clause overrides anaphora; otherwise inherit place_color.
    if did_split:
        if ref_colors:
            demo_color = ref_colors[0]
        else:
            demo_color = place_color
    else:
        # Unsplit sentence: if two distinct object colors appear and no pronoun links them, second is demo_color.
        if len(all_colors) >= 2 and not _PRONOUN_REF_RE.search(text_no_btn_ord):
            demo_color = all_colors[1]
        else:
            demo_color = place_color

    # 4. Determine temporal relation across the FULL sentence (invariant to fronted/shifted clauses).
    relation = _detect_relation(text_no_btn_ord)

    # 5. Determine placement ordinal: prefer ref_clause, fall back to full sentence (e.g. 'on the last target ...').
    ordinal = _extract_ordinal(ref_clause)
    if ordinal is None:
        ordinal = _extract_ordinal(text_no_btn_ord)
    if ordinal is None:
        m_imm = _IMMEDIATE_RE.search(text_no_btn_ord)
        if m_imm:
            rel_word = m_imm.group(2).lower()
            ordinal = -1 if rel_word.startswith(("before", "prior", "preced")) else 0
        else:
            ordinal = 0 if relation == "after" else -1

    return TaskIntent(
        raw_goal=text,
        place_color=place_color,
        demo_color=demo_color,
        relation=relation,
        ordinal=ordinal,
        button_ordinal=button_ordinal,
    )
