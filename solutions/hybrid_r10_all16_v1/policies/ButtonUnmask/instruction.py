"""Open-language instruction parser for sequential button-and-container tasks."""

from __future__ import annotations

from dataclasses import dataclass
import re

COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "orange": "orange",
    "amber": "orange",
    "tangerine": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "green": "green",
    "lime": "green",
    "emerald": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "turquoise": "cyan",
    "aqua": "cyan",
    "blue": "blue",
    "navy": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "lavender": "purple",
    "pink": "pink",
    "rose": "pink",
    "white": "white",
    "ivory": "white",
    "black": "black",
    "charcoal": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "brown": "brown",
}

COUNT_WORDS: dict[str, int] = {
    "one": 1,
    "single": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "both": 2,
    "pair": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}

_COLOR_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True)) + r")\b"
)

_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|skip|ignore|except(?:\s+for)?|excluding|other\s+than|without|not\s+the)\b"
)

_ALL_QUANT_RE = re.compile(r"\b(?:all|every|each)\b")
_PLURAL_NOUN_RE = re.compile(r"\b(?:containers|covers|cups|boxes|hoods|lids|ones|cubes|blocks)\b")
_COUNT_RE = re.compile(r"\b(two|both|three|four|five|six|seven|eight|[2-9])\b")

_BTN_ACTION = (
    r"(?:first\s+)?(?:press|push|hit|tap|click|activate)(?:ing|ed|es|s)?"
    r"\s+(?:on\s+)?(?:the\s+|a\s+)?(?:\w+\s+){0,2}?(?:button|switch)(?:\s+first)?"
)
_REVEAL_PURPOSE = (
    r"\s+to\s+(?:reveal|unmask|show|expose|see|uncover|display)\b[^.;]*?"
    r"(?=(?:,\s*)?(?:\bthen\b|\bnext\b|\band\s+then\b|\bafter\s+that\b|\bpick\b|\blift\b|\bgrab\b|\boperate\b)|[.;]|$)"
)


@dataclass(frozen=True)
class TargetSpec:
    """One ordered step in the container manipulation plan (`color='*'` means any non-excluded color)."""

    color: str
    quantifier: str = "single"  # "single" | "all" | "count"
    count: int | None = 1


@dataclass(frozen=True)
class TaskPlan:
    """Parsed high-level goal: optional button prerequisite, ordered target sequence, and excluded colors."""

    press_button: bool
    targets: tuple[TargetSpec, ...]
    excluded_colors: tuple[str, ...] = ()
    raw_goal: str = ""


def _strip_button_clause(text: str) -> tuple[bool, str]:
    """Detect button prerequisite and remove only the button sub-clause (including trailing reveal description)."""
    has_button = bool(re.search(r"\b(?:button|switch)\b", text))
    if not has_button:
        return False, text

    # Remove optional "after/before pressing the ... button (to reveal ...)" cleanly regardless of position
    cleaned = re.sub(
        r"(?:,?\s*\b(?:after|once|before)\b\s+)?"
        + _BTN_ACTION
        + r"(?:" + _REVEAL_PURPOSE + r")?"
        + r"(?:\s*(?:,|;|and\s+then|then|next|after\s+that))?",
        " ",
        text,
        count=1,
    )
    # Remove any bare trailing "the <color> button/switch" residue if phrased passively
    if re.search(r"\b(?:button|switch)\b", cleaned):
        cleaned = re.sub(
            r"\b(?:the\s+|a\s+)?(?:\w+\s+){0,2}?(?:button|switch)\b(?:" + _REVEAL_PURPOSE + r")?",
            " ",
            cleaned,
        )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:")
    return True, cleaned


def _reorder_before_after(text: str) -> list[str]:
    """Split top-level sentence segments and normalize 'before X, Y' and 'X, after Y' ordering."""
    segments = [s.strip(" ,.;:") for s in re.split(r"[.;]+", text) if s.strip(" ,.;:")]
    ordered: list[str] = []
    for seg in segments:
        # Pattern 1: "before <A>, <B>" -> execute B then A
        m_before = re.match(r"^before\s+(.+?),\s+(.+)$", seg)
        if m_before and _COLOR_PATTERN.search(m_before.group(1)) and _COLOR_PATTERN.search(m_before.group(2)):
            ordered.extend(_reorder_before_after(m_before.group(2)))
            ordered.extend(_reorder_before_after(m_before.group(1)))
            continue
        # Pattern 2: "<A>,? after <B>" (excluding forward connectors "after that" / "afterwards")
        m_after = re.search(r"(?:,\s*|\s+)after\s+(?!that\b|wards\b)(.+)$", seg)
        if m_after:
            left = seg[: m_after.start()].strip(" ,")
            right = m_after.group(1).strip(" ,")
            if _COLOR_PATTERN.search(left) and _COLOR_PATTERN.search(right):
                ordered.extend(_reorder_before_after(right))
                ordered.extend(_reorder_before_after(left))
                continue
        ordered.append(seg)
    return ordered


def _split_clauses(text: str) -> list[str]:
    """Split normalized container instructions into sequentially ordered clauses."""
    reordered = _reorder_before_after(text)
    delim = re.compile(
        r"(?:,\s*(?:and\s+)?(?:then|followed\s+by|next|after\s+that|afterwards|finally|lastly|last)\b)"
        r"|(?:\b(?:followed\s+by|and\s+then|after\s+that|afterwards|then|next|finally|lastly)\b)"
        r"|(?:,\s*(?:and\s+)?(?!except\b|excluding\b|without\b|other\s+than\b|not\b))"
        r"|(?:\band\b(?=\s+(?:the|a|an|all|every|each|both|one|two|three|four|five|six|seven|eight|[2-9]|pick|lift|uncover|grab|do\s+not|don't|never|avoid)))"
    )
    clauses: list[str] = []
    for seg in reordered:
        for p in delim.split(seg):
            s = p.strip(" ,.;:")
            if s:
                clauses.append(s)
    return clauses


def _parse_single_clause(clause: str) -> tuple[list[TargetSpec], list[str]]:
    """Extract target specs and excluded colors from one ordered clause."""
    neg_m = _NEGATION_RE.search(clause)
    if neg_m is not None:
        before = clause[: neg_m.start()].strip(" ,")
        after = clause[neg_m.start() :].strip(" ,")
        neg_colors = [COLOR_SYNONYMS[c] for c in _COLOR_PATTERN.findall(after)]
        if before:
            pos_specs, more_neg = _parse_single_clause(before)
            # Exclusion-only positive prefix such as "uncover every container except the red one"
            if not pos_specs and (_ALL_QUANT_RE.search(before) or _PLURAL_NOUN_RE.search(before)):
                pos_specs = [TargetSpec(color="*", quantifier="all", count=None)]
            return pos_specs, neg_colors + more_neg
        return [], neg_colors

    colors = [COLOR_SYNONYMS[c] for c in _COLOR_PATTERN.findall(clause)]
    if not colors:
        return [], []

    cnt_m = _COUNT_RE.search(clause)
    if cnt_m is not None:
        tok = cnt_m.group(1)
        n = int(tok) if tok.isdigit() else COUNT_WORDS[tok]
        return [TargetSpec(color=c, quantifier="count", count=n) for c in colors], []

    if _ALL_QUANT_RE.search(clause):
        return [TargetSpec(color=c, quantifier="all", count=None) for c in colors], []

    if len(colors) == 1 and _PLURAL_NOUN_RE.search(clause) and not re.search(r"\b(?:the\s+one|one|a|an|single)\b", clause):
        return [TargetSpec(color=colors[0], quantifier="all", count=None)], []

    return [TargetSpec(color=c, quantifier="single", count=1) for c in colors], []


def parse_instruction(goal: str) -> TaskPlan:
    """Parse a natural-language task goal into a structured TaskPlan."""
    text = (goal or "").strip().lower()
    press_button, body = _strip_button_clause(text)
    clauses = _split_clauses(body)
    targets: list[TargetSpec] = []
    excluded: list[str] = []
    for clause in clauses:
        specs, neg = _parse_single_clause(clause)
        targets.extend(specs)
        excluded.extend(neg)

    ex_set = set(excluded)
    if ex_set:
        targets = [t for t in targets if t.color not in ex_set]
        # If the instruction asked to pick up containers purely via exclusion ("except red"), include wildcard target
        if not targets and re.search(r"\b(?:all|every|each|pick|lift|uncover|grab|other|rest|remaining)\b", body):
            targets = [TargetSpec(color="*", quantifier="all", count=None)]

    return TaskPlan(
        press_button=press_button,
        targets=tuple(targets),
        excluded_colors=tuple(dict.fromkeys(excluded)),
        raw_goal=goal or "",
    )
