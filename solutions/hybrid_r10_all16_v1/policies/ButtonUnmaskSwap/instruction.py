"""Open-language instruction parser for ButtonUnmaskSwap."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Lightness/intensity modifiers that precede color nouns (never standalone color targets)
_LIGHTNESS_MODIFIERS = r"(?:dark|light|bright|pale|deep|vivid|dull|soft|pastel|neon)\s+"

COLOR_ALIASES: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "ruby": "red",
    "pink": "pink",
    "rose": "pink",
    "salmon": "pink",
    "orange": "orange",
    "amber": "orange",
    "tangerine": "orange",
    "brown": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "lemon": "yellow",
    "green": "green",
    "emerald": "green",
    "lime": "green",
    "olive": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "indigo": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "lavender": "purple",
    "lilac": "purple",
    "white": "white",
    "ivory": "white",
    "cream": "white",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "black": "black",
    "charcoal": "black",
}

_COLOR_PATTERN = re.compile(
    r"\b(?:" + _LIGHTNESS_MODIFIERS + r")?(" + "|".join(sorted(COLOR_ALIASES.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_NEGATION_CLAUSE_RE = re.compile(
    r"(?:\b(?:do not|don't|never|avoid|ignore|skip|except|excluding|not)\b[^.,;]*)",
    re.IGNORECASE,
)

# Match button-pressing action phrases specifically (including optional "to reveal ..." purpose)
# without swallowing subsequent target-lifting phrases after "before"/"then"/",".
_BUTTON_ACTION_RE = re.compile(
    r"(?:\b(?:first|after|initially)\s+)?"
    r"\b(?:press(?:ing)?|push(?:ing)?|hit(?:ting)?|tap(?:ping)?|activate|activating|click(?:ing)?)\b"
    r"[^.,;]*?\bbuttons?\b"
    r"(?:\s+(?:once|twice|each|on the table|in any order|first|to\s+(?:reveal|unmask|uncover)\s+[^.,;]*?))*"
    r"(?=\s*(?:[,;.]|\bthen\b|\bbefore\b|\band\s+(?:then\s+)?(?:pick|lift|grab|select|choose|uncover)|$))",
    re.IGNORECASE,
)

_ORDINAL_MAP = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "last": 99,
    "lastly": 99,
    "finally": 99,
}

_ORDINAL_RE = re.compile(
    r"\b(" + "|".join(_ORDINAL_MAP.keys()) + r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedGoal:
    raw: str
    required_buttons: int
    target_colors: tuple[str, ...]
    excluded_colors: tuple[str, ...]


def _parse_button_requirement(text: str) -> int:
    low = text.lower()
    if "button" not in low:
        return 0
    # Plural/multi-button paraphrases: "both buttons", "two buttons", "each button",
    # "left button and (the) right button", "first button ... second button", plural "buttons"
    if re.search(r"\b(both|two|2|all|each|every)\b[^.,;]*\bbuttons?\b", low):
        return 2
    if re.search(r"\bbuttons?\b[^.,;]*\b(both|twice|each)\b", low):
        return 2
    if len(re.findall(r"\bbutton\b", low)) >= 2:
        return 2
    if re.search(r"\bbuttons\b", low):
        return 2
    return 1


def _strip_button_phrases(text: str) -> str:
    """Remove only button-pressing action phrases while keeping all cube/container target clauses."""
    # Handle "Press both buttons before picking up X" -> strip "Press both buttons before" cleanly
    s = _BUTTON_ACTION_RE.sub(" ", text)
    # Remove dangling "before" right before a verb like "before picking up ..." left by stripping button phrase
    s = re.sub(r"^\s*(?:[,;.\s]*\b(?:and|then|before|after)\b\s*)+", "", s, flags=re.IGNORECASE)
    # Also strip any remaining standalone button-only sub-clause (e.g. "after both buttons are pressed")
    parts = re.split(r"([,;.]|\bthen\b)", s, flags=re.IGNORECASE)
    out: list[str] = []
    for tok in parts:
        low = tok.lower()
        if "button" in low and not any(
            w in low for w in ("cube", "block", "container", "cover", "cup", "box", "pick", "lift", "grab", "hiding")
        ):
            continue
        out.append(tok)
    return "".join(out).strip()


def _extract_colors(text: str) -> list[str]:
    return [COLOR_ALIASES[m.group(1).lower()] for m in _COLOR_PATTERN.finditer(text)]


def _resolve_local_temporal_clause(clause: str) -> list[str]:
    """Resolve local 'before X, Y' or 'X after Y' ordering strictly within one sub-clause."""
    # Case 1: "before <A>, <B>" where both A and B name target colors -> B precedes A
    m_bef = re.match(r"^\s*before\b([^,;]+),\s*(.+)$", clause, flags=re.IGNORECASE)
    if m_bef:
        c_a = _extract_colors(m_bef.group(1))
        c_b = _extract_colors(m_bef.group(2))
        if c_a and c_b:
            return c_b + c_a

    # Case 2: "<A> after <B>" (not starting with "after ...") where both A and B name target colors -> B precedes A
    m_aft = re.match(r"^\s*(?!after\b)(.+?)\s+\bafter\b\s+(.+)$", clause, flags=re.IGNORECASE)
    if m_aft:
        c_a = _extract_colors(m_aft.group(1))
        c_b = _extract_colors(m_aft.group(2))
        if c_a and c_b:
            return c_b + c_a

    return _extract_colors(clause)


def parse_instruction(goal: str) -> ParsedGoal:
    """Parse natural-language instruction into button prerequisite + ordered target colors."""
    raw = str(goal or "").strip()
    required_buttons = _parse_button_requirement(raw)

    # Extract negated/excluded colors first
    excluded: list[str] = []
    for m in _NEGATION_CLAUSE_RE.finditer(raw):
        for col in _extract_colors(m.group(0)):
            if col not in excluded:
                excluded.append(col)

    cleaned = _NEGATION_CLAUSE_RE.sub(" ", raw)
    target_text = _strip_button_phrases(cleaned)

    # Split into sentence/major sequential clauses while keeping local "before A, B" pairs intact!
    # Protect comma inside "before <short>, <short>" from being split apart.
    protected = re.sub(
        r"(\bbefore\b[^.,;]{1,60}),\s*",
        r"\1 __BEF_COMMA__ ",
        target_text,
        flags=re.IGNORECASE,
    )
    raw_clauses = [
        c.replace(" __BEF_COMMA__ ", ", ").strip()
        for c in re.split(
            r"(?:[.;]\s*|\bfollowed by\b|\bthen\b|\band\s+(?:then|finally|lastly)\b|,\s*(?:and\s+)?)",
            protected,
            flags=re.IGNORECASE,
        )
        if c.strip()
    ]

    ordered_items: list[tuple[int, int, str]] = []
    seq_idx = 0
    seen_ordinals: list[int] = []
    for clause in raw_clauses:
        cols = _resolve_local_temporal_clause(clause)
        if not cols:
            continue
        ord_m = _ORDINAL_RE.search(clause)
        ord_val = _ORDINAL_MAP[ord_m.group(1).lower()] if ord_m else None
        if ord_val is not None:
            seen_ordinals.append(ord_val)
        for col in cols:
            if col in excluded:
                continue
            rank = ord_val if ord_val is not None else (50 + seq_idx)
            ordered_items.append((rank, seq_idx, col))
            seq_idx += 1

    # Reorder by ordinal only if explicit ordinals appear out of ascending order
    if len(seen_ordinals) >= 2 and seen_ordinals != sorted(seen_ordinals):
        ordered_items.sort(key=lambda item: (item[0], item[1]))

    targets: list[str] = []
    for _, _, col in ordered_items:
        if not targets or targets[-1] != col:
            targets.append(col)

    return ParsedGoal(
        raw=raw,
        required_buttons=required_buttons,
        target_colors=tuple(targets),
        excluded_colors=tuple(excluded),
    )
