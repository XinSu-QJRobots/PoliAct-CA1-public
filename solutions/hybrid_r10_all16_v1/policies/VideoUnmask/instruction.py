"""General open-language instruction parser for ordered container unmasking."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


CANONICAL_COLORS: tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "pink",
    "white",
    "gray",
    "black",
    "brown",
)

COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "ruby": "red",
    "maroon": "red",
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
    "olive": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "blue": "blue",
    "navy": "blue",
    "cobalt": "blue",
    "azure": "blue",
    "sapphire": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "lavender": "purple",
    "indigo": "purple",
    "plum": "purple",
    "pink": "pink",
    "rose": "pink",
    "white": "white",
    "ivory": "white",
    "snow": "white",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "black": "black",
    "charcoal": "black",
    "brown": "brown",
    "tan": "brown",
    "beige": "brown",
}

_COLOR_ALT = "|".join(sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True))
_COLOR_TOKEN_RE = re.compile(rf"\b({_COLOR_ALT})\b")

_COUNT_WORDS: dict[str, int] = {
    "one": 1,
    "single": 1,
    "two": 2,
    "both": 2,
    "pair": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}

# Match an exclusion/negation span running from a negation trigger to the end of its clause
# (or up to a major positive-clause boundary), capturing any paraphrased phrasing such as:
# "except the cover hiding the red cube", "other than the one with the blue cube",
# "do not lift the red container", "skip yellow and orange".
_EXCLUSION_SPAN_RE = re.compile(
    r"\b(?:do\s+not|don't|never|not|except(?:\s+for)?|other\s+than|excluding|without|"
    r"skip(?:ping)?|avoid(?:ing)?|besides|ignoring)\b[^,;.]*"
)

_ORDINAL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(?:1st|first|firstly)\b"), 1),
    (re.compile(r"\b(?:2nd|second|secondly)\b"), 2),
    (re.compile(r"\b(?:3rd|third|thirdly)\b"), 3),
    (re.compile(r"\b(?:4th|fourth|fourthly)\b"), 4),
    (re.compile(r"\b(?:5th|fifth|fifthly)\b"), 5),
    (re.compile(r"\b(?:last|lastly|finally)\b"), 99),
]

_FORWARD_CONNECTOR_RE = re.compile(
    r"(?:\s*;\s*"
    r"|\s*,?\s*\bfollowed\s+by\b\s*"
    r"|\s*,?\s*\band\s+then\b\s*"
    r"|\s*,?\s*\bafter\s+that\b\s*,?\s*"
    r"|\s*,?\s*\bafterwards?\b\s*,?\s*"
    r"|\s*,?\s*\band\s+finally\b\s*"
    r"|\s*,?\s*\bfinally\b\s*,?\s*"
    r"|\s*,?\s*\blastly\b\s*,?\s*"
    r"|\s*,?\s*\bnext\b\s*,?\s*"
    r"|\s*,?\s*\bthen\b\s*,?\s*"
    r"|\s*,\s*)"
)

_HIDDEN_RELATION_RE = re.compile(
    r"\b(?:hiding|covering|containing|concealing|underneath|beneath|over|with)\b"
)

_CONTAINER_NOUN_RE = re.compile(
    r"\b(?:containers?|covers?|cups?|box(?:es)?|lids?|hoods?|caps?|ones?)\b"
)

_UNIVERSAL_ACTION_RE = re.compile(
    r"\b(?:all|every|each|everything|remaining|other|rest|hidden|containers?|covers?|"
    r"cubes?|blocks?|unmask|uncover|lift|pick\s+up|open|reveal)\b"
)


@dataclass(frozen=True)
class TargetGroup:
    """One ordered stage in the unmasking sequence."""

    color: str  # canonical color name or "any"
    select_all: bool = True
    count: int | None = None
    excluded: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ParsedInstruction:
    """Structured plan parsed from a natural-language task goal."""

    raw_goal: str
    groups: tuple[TargetGroup, ...]
    excluded_colors: frozenset[str] = field(default_factory=frozenset)


def _strip_video_preamble(text: str) -> str:
    """Remove leading framing clauses such as 'Watch the video carefully, then ...'."""
    m = re.match(
        r"^\s*(?:please\s+)?(?:watch|observe|view|look\s+at|review)\s+.*?"
        r"(?:carefully\s*)?(?:,|and\s+then|then|and)\s+",
        text,
    )
    if m:
        return text[m.end() :]
    return text


def _extract_cube_colors_from_span(span: str) -> list[tuple[str, int, int]]:
    """Extract hidden-object color mentions from a clause, ignoring container exterior colors.

    Example: 'the white cover hiding the red cube' -> [('red', ...)] (ignores 'white' modifying 'cover').
    """
    matches = list(_COLOR_TOKEN_RE.finditer(span))
    if not matches:
        return []
    rel = _HIDDEN_RELATION_RE.search(span)
    if rel is not None:
        after_rel = [m for m in matches if m.start() >= rel.end()]
        if after_rel:
            # Verify any pre-relation color was actually modifying a container noun before dropping it
            filtered = []
            for m in matches:
                if m.start() >= rel.end():
                    filtered.append((COLOR_SYNONYMS[m.group(1)], m.start(), m.end()))
                else:
                    between = span[m.end() : rel.start()]
                    if not _CONTAINER_NOUN_RE.search(between):
                        filtered.append((COLOR_SYNONYMS[m.group(1)], m.start(), m.end()))
            if filtered:
                return filtered
    return [(COLOR_SYNONYMS[m.group(1)], m.start(), m.end()) for m in matches]


def _extract_exclusions(clause: str) -> tuple[str, set[str]]:
    """Extract negated/excluded colors across arbitrary paraphrases and return cleaned clause."""
    excluded: set[str] = set()

    def _consume(match: re.Match[str]) -> str:
        span = match.group(0)
        cols = _extract_cube_colors_from_span(span)
        if cols:
            for c, _, _ in cols:
                excluded.add(c)
            return " "
        # No color mentioned inside negation span: leave untouched
        return span

    cleaned = _EXCLUSION_SPAN_RE.sub(_consume, clause)
    return cleaned, excluded


def _quantifier_for_mention(
    clause: str, start: int, end: int, *, prev_end: int = 0
) -> tuple[bool, int | None]:
    """Infer (select_all, explicit_count) from clause prefix/context around a color mention.

    Scopes the left context strictly after the preceding color mention (prev_end) so
    uncomma'd multi-mention clauses ('a single red cube and two blue cubes') never bleed quantifiers.
    """
    left = clause[prev_end:start]
    right = clause[end : min(len(clause), end + 30)]
    window = left + " " + right

    # Explicit numeric digit anywhere in the left scope before a container/cube noun or color
    m_num = re.search(
        r"\b(\d+)\s+(?:of\s+the\s+)?(?:containers?|covers?|cups?|box(?:es)?|lids?|cubes?|blocks?|ones?)?\b",
        left,
    )
    if m_num:
        n = int(m_num.group(1))
        return (n > 1, n)

    m_only = re.search(r"\b(?:only|just|exactly)\s+(one|single|two|three|four|five|six|\d+)\b", left)
    if m_only:
        tok = m_only.group(1)
        n = int(tok) if tok.isdigit() else _COUNT_WORDS.get(tok, 1)
        return (n > 1, n)

    # Explicit count word ("one container hiding a red cube", "two containers hiding blue cubes", "both")
    # Exclude "the one hiding..." (pronoun 'the one' means definite singular, handled smoothly)
    for word, n in _COUNT_WORDS.items():
        if word == "one" and re.search(r"\bthe\s+one\b", left):
            continue
        if re.search(
            rf"\b{word}\b(?:\s+of\s+the)?\s+(?:containers?|covers?|cups?|box(?:es)?|lids?|cubes?|blocks?|hidden)?",
            left,
        ):
            if word == "both":
                return (True, 2)
            return (n > 1, n)

    if re.search(r"\b(?:all|every|each|both|containers|covers|cups|boxes|lids|cubes|blocks|ones|objects)\b", window):
        return (True, None)

    return (True, None)


def _clause_ordinal(clause: str) -> int | None:
    for pat, rank in _ORDINAL_PATTERNS:
        if pat.search(clause):
            return rank
    return None


def _split_before_after(clause: str) -> list[str]:
    """Handle temporal inversions like 'pick up red after blue' or 'before red, pick up blue'."""
    c = clause.strip()
    m_before_lead = re.match(r"^\s*before\s+(.+?)\s*,\s*(.+)$", c)
    if (
        m_before_lead
        and _COLOR_TOKEN_RE.search(m_before_lead.group(1))
        and _COLOR_TOKEN_RE.search(m_before_lead.group(2))
    ):
        return [m_before_lead.group(2), m_before_lead.group(1)]

    m_after = re.split(r"\bafter\b(?!\s+(?:that|wards?)\b)", c, maxsplit=1)
    if len(m_after) == 2 and _COLOR_TOKEN_RE.search(m_after[0]) and _COLOR_TOKEN_RE.search(m_after[1]):
        return [m_after[1], m_after[0]]

    m_before = re.split(r"\bbefore\b", c, maxsplit=1)
    if len(m_before) == 2 and _COLOR_TOKEN_RE.search(m_before[0]) and _COLOR_TOKEN_RE.search(m_before[1]):
        return [m_before[0], m_before[1]]

    return [c]


def parse_instruction(goal: str) -> ParsedInstruction:
    """Parse natural-language VideoUnmask instruction into ordered target groups."""
    raw = str(goal or "").strip()
    norm = re.sub(r"\s+", " ", raw.lower()).strip()
    body = _strip_video_preamble(norm)

    if re.match(r"^\s*before\s+", body):
        raw_clauses = _split_before_after(body)
    else:
        raw_clauses = [body]

    clauses: list[str] = []
    for rc in raw_clauses:
        for part in _FORWARD_CONNECTOR_RE.split(rc):
            part = part.strip(" .!?:")
            if not part:
                continue
            clauses.extend(_split_before_after(part))

    global_excluded: set[str] = set()
    staged: list[tuple[int | None, int, TargetGroup]] = []

    for idx, clause in enumerate(clauses):
        cleaned, excl = _extract_exclusions(clause)
        global_excluded.update(excl)
        ord_rank = _clause_ordinal(cleaned)

        mentions = _extract_cube_colors_from_span(cleaned)
        if mentions:
            prev_end = 0
            for color, st, en in mentions:
                if color in excl:
                    prev_end = en
                    continue
                sel_all, count = _quantifier_for_mention(cleaned, st, en, prev_end=prev_end)
                prev_end = en
                staged.append(
                    (
                        ord_rank,
                        idx,
                        TargetGroup(color=color, select_all=sel_all, count=count, excluded=frozenset(excl)),
                    )
                )
        elif excl and _UNIVERSAL_ACTION_RE.search(cleaned):
            staged.append(
                (ord_rank, idx, TargetGroup(color="any", select_all=True, count=None, excluded=frozenset(excl)))
            )

    if sum(1 for r, _, _ in staged if r is not None and r < 99) >= 2:
        staged.sort(key=lambda item: (item[0] if item[0] is not None else 50, item[1]))

    groups: list[TargetGroup] = []
    for _, _, grp in staged:
        if grp.color != "any" and grp.color in global_excluded:
            continue
        groups.append(grp)

    # Interleaved repeated same-color stages ("a red cube, then green, then another red cube"):
    # earlier non-universal stages consume 1 matching cover so later stages still have targets.
    color_counts: dict[str, int] = {}
    for g in groups:
        if g.color != "any":
            color_counts[g.color] = color_counts.get(g.color, 0) + 1
    if any(n > 1 for n in color_counts.values()):
        seen_so_far: dict[str, int] = {}
        adjusted: list[TargetGroup] = []
        for g in groups:
            if g.color != "any" and color_counts.get(g.color, 0) > 1:
                idx_c = seen_so_far.get(g.color, 0)
                seen_so_far[g.color] = idx_c + 1
                is_last = idx_c == color_counts[g.color] - 1
                if g.count is None and not is_last:
                    adjusted.append(
                        TargetGroup(color=g.color, select_all=False, count=1, excluded=g.excluded)
                    )
                    continue
            adjusted.append(g)
        groups = adjusted

    # Universal unmasking fallback (handles both "all containers except X" and color-free
    # goals such as "Uncover all hidden cubes" / "Lift every container")
    if not groups and (global_excluded or _UNIVERSAL_ACTION_RE.search(body)):
        groups.append(
            TargetGroup(color="any", select_all=True, count=None, excluded=frozenset(global_excluded))
        )

    return ParsedInstruction(
        raw_goal=raw,
        groups=tuple(groups),
        excluded_colors=frozenset(global_excluded),
    )
