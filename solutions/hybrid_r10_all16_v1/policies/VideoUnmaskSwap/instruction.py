"""Open-language instruction parser for ordered color-container tasks."""

from __future__ import annotations

from dataclasses import dataclass
import re


COLOR_SYNONYMS: dict[str, str] = {
    "red": "red",
    "crimson": "red",
    "maroon": "red",
    "scarlet": "red",
    "orange": "orange",
    "amber": "orange",
    "brown": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "green": "green",
    "lime": "green",
    "emerald": "green",
    "olive": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "light blue": "cyan",
    "sky blue": "cyan",
    "blue": "blue",
    "navy": "blue",
    "cobalt": "blue",
    "indigo": "blue",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "pink": "purple",
    "lavender": "purple",
    "black": "black",
    "charcoal": "black",
    "gray": "gray",
    "grey": "gray",
    "silver": "gray",
    "white": "white",
}

_SHADE_MODIFIERS = re.compile(
    r"\b(?:dark|light|bright|deep|pale|vivid|dull|pastel)\s+(?="
    + "|".join(re.escape(k) for k in sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True) if " " not in k)
    + r"\b)",
    re.IGNORECASE,
)

_COLOR_KEYS_SORTED = sorted(COLOR_SYNONYMS.keys(), key=len, reverse=True)
_COLOR_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _COLOR_KEYS_SORTED) + r")\b",
    re.IGNORECASE,
)

_COUNT_WORDS: dict[str, int] = {
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "two": 2,
    "both": 2,
    "pair": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}

_ORDINAL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(first|1st|initially)\b", re.I), 1),
    (re.compile(r"\b(second|2nd)\b", re.I), 2),
    (re.compile(r"\b(third|3rd)\b", re.I), 3),
    (re.compile(r"\b(fourth|4th)\b", re.I), 4),
    (re.compile(r"\b(fifth|5th)\b", re.I), 5),
    (re.compile(r"\b(finally|lastly|last)\b", re.I), 99),
]

_NEGATION_PREFIX = re.compile(
    r"\b(do\s+not|don't|never|avoid|skip|ignore|except(?:\s+for)?|excluding|other\s+than|not\s+the)\b",
    re.IGNORECASE,
)

_PLURAL_ALL = re.compile(r"\b(all|every|each|any)\b", re.IGNORECASE)
_PLURAL_NOUN = re.compile(
    r"\b(containers|covers|cups|boxes|hoods|ones|cubes|blocks|objects)\b",
    re.IGNORECASE,
)
_SINGULAR_DETERMINER = re.compile(
    r"\b(the\s+one|the\s+container|the\s+cover|the\s+cup|the\s+box|a\s+container|an?\s+cover|single)\b",
    re.IGNORECASE,
)

# Preserve "finally"/"lastly" at the start of the following clause via lookahead so ordinal tags are never lost
_CLAUSE_SPLIT = re.compile(
    r"(?:;|(?:\band\s+)?(?:followed\s+by|then|next|after\s+that|afterwards|subsequently)\b"
    r"|(?:\band\s+)?(?=\b(?:finally|lastly)\b)|\.(?:\s+|$)|,(?:\s+|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TargetStage:
    """One ordered target group requested by the episode instruction."""

    color: str  # canonical color name, or "*" for complement/all-except clauses
    scope: str = "one"  # "one", "all", "count", or "complement"
    count: int | None = 1
    excluded: tuple[str, ...] = ()
    raw_clause: str = ""


def _normalize_shades(text: str) -> str:
    """Preserve explicit compound names like 'light blue', strip other shade adjectives before colors."""
    # Protect explicit two-word color keys before stripping shade modifiers
    protected = re.sub(r"\blight\s+blue\b", "__LIGHT_BLUE__", text, flags=re.IGNORECASE)
    protected = re.sub(r"\bsky\s+blue\b", "__SKY_BLUE__", protected, flags=re.IGNORECASE)
    stripped = _SHADE_MODIFIERS.sub("", protected)
    stripped = stripped.replace("__LIGHT_BLUE__", "light blue").replace("__SKY_BLUE__", "sky blue")
    return stripped


def _parse_quantifier(clause: str) -> tuple[str, int | None]:
    if _PLURAL_ALL.search(clause):
        return "all", None
    m_num = re.search(
        r"\b(both|two|three|four|five|six|\d+)\s+(?:\w+\s+){0,2}?(?:containers|covers|cups|boxes|hoods|ones|cubes|blocks|hiding)\b",
        clause,
        re.IGNORECASE,
    )
    if m_num:
        tok = m_num.group(1).lower()
        if tok == "both":
            return "all", None
        val = int(tok) if tok.isdigit() else _COUNT_WORDS.get(tok, 1)
        return ("count", val) if val > 1 else ("one", 1)
    if _PLURAL_NOUN.search(clause) and not _SINGULAR_DETERMINER.search(clause):
        return "all", None
    return "one", 1


def _clause_ordinal(clause: str) -> int | None:
    for pat, rank in _ORDINAL_PATTERNS:
        if pat.search(clause):
            return rank
    return None


def _is_bare_color_clause(clause: str) -> bool:
    """True if clause is essentially a bare color item inside a comma/and list (e.g. 'green', 'and blue')."""
    if _SINGULAR_DETERMINER.search(clause) or re.search(r"\bone\b", clause, re.I):
        return False
    cleaned = re.sub(r"\b(and|the|containers|covers|cups|boxes|hoods|ones|cubes|blocks)\b", "", clause, flags=re.I)
    cleaned = _COLOR_PATTERN.sub("", cleaned).strip(" ,.;")
    return len(cleaned) == 0


def _split_and_order_clauses(text: str) -> list[str]:
    """Split instruction into ordered positive/exclusion clauses while preserving temporal structure."""
    # Strip leading video-watching preamble
    cleaned = re.sub(
        r"^.*?\b(?:watch|observe|view|see)\b[^.,;]*?(?:video|demonstration|clip|motion|carefully)[,;\s]*(?:and\s+)?(?:then\s+)?",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not cleaned.strip():
        cleaned = text.strip()
    cleaned = _normalize_shades(cleaned)

    # Handle sentence-level leading temporal prepositions BEFORE comma splitting:
    #   "Before lifting the blue container, lift the red container" -> [lift red, lifting blue]
    #   "After lifting the blue container, lift the red container"  -> [lifting blue, lift red]
    sentences = [s.strip() for s in re.split(r"(?:\.(?:\s+|$)|;)", cleaned) if s and s.strip()]
    expanded_sentences: list[str] = []
    for sent in sentences:
        m_lead_before = re.match(r"^\s*before\s+([^,]+),\s*(.+)$", sent, re.IGNORECASE)
        if m_lead_before and _COLOR_PATTERN.search(m_lead_before.group(1)) and _COLOR_PATTERN.search(m_lead_before.group(2)):
            expanded_sentences.append(m_lead_before.group(2).strip())
            expanded_sentences.append(m_lead_before.group(1).strip())
            continue
        m_lead_after = re.match(r"^\s*after\s+([^,]+),\s*(.+)$", sent, re.IGNORECASE)
        if m_lead_after and _COLOR_PATTERN.search(m_lead_after.group(1)) and _COLOR_PATTERN.search(m_lead_after.group(2)):
            expanded_sentences.append(m_lead_after.group(1).strip())
            expanded_sentences.append(m_lead_after.group(2).strip())
            continue
        expanded_sentences.append(sent)

    # Split each sentence into clauses while propagating shared list quantifiers
    _SEQ_CONN = re.compile(r"\b(?:then|followed\s+by|next|after\s+that|afterwards|subsequently|finally|lastly)\b", re.I)
    raw_parts: list[str] = []
    for sent in expanded_sentences:
        parts = [p.strip() for p in _CLAUSE_SPLIT.split(sent) if p and p.strip()]
        # Detect shared quantifier across a non-sequential color list like "Lift all the red, green, and blue containers"
        sent_has_all = (
            not _SEQ_CONN.search(sent)
            and (
                bool(_PLURAL_ALL.search(sent))
                or (bool(_PLURAL_NOUN.search(sent)) and not bool(_SINGULAR_DETERMINER.search(sent)))
            )
        )
        list_mode = False
        for i, p in enumerate(parts):
            if _NEGATION_PREFIX.search(p):
                list_mode = False
                raw_parts.append(p)
                continue
            if i == 0 and sent_has_all and _COLOR_PATTERN.search(p):
                if len(parts) >= 2 and all(_is_bare_color_clause(q) for q in parts[1:] if _COLOR_PATTERN.search(q)):
                    list_mode = True
            if list_mode and i > 0 and _COLOR_PATTERN.search(p) and not _PLURAL_ALL.search(p):
                p = f"all {p}"
            raw_parts.append(p)

    # Merge leading standalone ordinal markers (e.g., "First," / "Second,") with the following clause
    merged_parts: list[str] = []
    pending_ord = ""
    for part in raw_parts:
        if not _COLOR_PATTERN.search(part) and _clause_ordinal(part) is not None and len(part.split()) <= 2:
            pending_ord = (pending_ord + " " + part).strip()
            continue
        if pending_ord:
            part = f"{pending_ord} {part}"
            pending_ord = ""
        merged_parts.append(part)

    ordered: list[str] = []
    for part in merged_parts:
        # Never split an exclusion/negation clause on 'and' so negation applies to all listed colors
        if _NEGATION_PREFIX.search(part):
            ordered.append(part)
            continue
        # Handle inline "X after Y" (inversion) when not "after that" / "afterwards"
        m_after = re.search(r"^(.+?)\s+\bafter\b\s+(.+)$", part, re.IGNORECASE)
        if m_after and _COLOR_PATTERN.search(m_after.group(1)) and _COLOR_PATTERN.search(m_after.group(2)):
            ordered.append(m_after.group(2).strip())
            ordered.append(m_after.group(1).strip())
            continue
        # Handle inline "X before Y" (already forward order)
        m_before = re.search(r"^(.+?)\s+\bbefore\b\s+(.+)$", part, re.IGNORECASE)
        if m_before and _COLOR_PATTERN.search(m_before.group(1)) and _COLOR_PATTERN.search(m_before.group(2)):
            ordered.append(m_before.group(1).strip())
            ordered.append(m_before.group(2).strip())
            continue
        # Split remaining "A and B" when both halves contain a color mention, propagating shared quantifier
        if len(_COLOR_PATTERN.findall(part)) >= 2 and re.search(r"\band\b", part, re.IGNORECASE):
            sub_parts = [sp.strip() for sp in re.split(r"\band\b", part, flags=re.IGNORECASE) if sp.strip()]
            if sum(1 for sp in sub_parts if _COLOR_PATTERN.search(sp)) >= 2:
                shared_all = bool(_PLURAL_ALL.search(part)) or (
                    bool(_PLURAL_NOUN.search(part)) and not bool(_SINGULAR_DETERMINER.search(part))
                )
                for sp in sub_parts:
                    if shared_all and _COLOR_PATTERN.search(sp) and not _PLURAL_ALL.search(sp):
                        sp = f"all {sp}"
                    ordered.append(sp)
                continue
        ordered.append(part)
    return ordered


def parse_instruction(goal: str) -> list[TargetStage]:
    """Parse natural-language instruction into an ordered list of TargetStage."""
    if not goal or not isinstance(goal, str):
        return []

    clauses = _split_and_order_clauses(goal)
    excluded_colors: set[str] = set()
    staged: list[tuple[int | None, int, TargetStage]] = []
    has_complement_head = False

    for idx, clause in enumerate(clauses):
        m_excl = _NEGATION_PREFIX.search(clause)
        if m_excl:
            head = clause[: m_excl.start()].strip()
            tail = clause[m_excl.start() :].strip()
            clause_excl: list[str] = []
            for m in _COLOR_PATTERN.finditer(tail):
                c_name = COLOR_SYNONYMS[m.group(1).lower()]
                excluded_colors.add(c_name)
                clause_excl.append(c_name)

            # Complement phrasing: e.g., "Uncover all containers except the red one"
            if head and not _COLOR_PATTERN.search(head) and (_PLURAL_ALL.search(head) or _PLURAL_NOUN.search(head)):
                has_complement_head = True
                staged.append(
                    (
                        _clause_ordinal(head),
                        idx * 10,
                        TargetStage(
                            color="*",
                            scope="complement",
                            count=None,
                            excluded=tuple(sorted(set(clause_excl))),
                            raw_clause=clause,
                        ),
                    )
                )
                continue

            clause = head
            if not clause:
                continue

        matches = list(_COLOR_PATTERN.finditer(clause))
        if not matches:
            continue

        scope, count = _parse_quantifier(clause)
        ordinal = _clause_ordinal(clause)
        for sub_i, m in enumerate(matches):
            canonical = COLOR_SYNONYMS[m.group(1).lower()]
            staged.append(
                (
                    ordinal,
                    idx * 10 + sub_i,
                    TargetStage(color=canonical, scope=scope, count=count, raw_clause=clause),
                )
            )

    # Filter any explicitly excluded colors from positive stages (keeping complement stages intact)
    result_items: list[tuple[int | None, int, TargetStage]] = []
    for ord_v, pos, st in staged:
        if st.scope == "complement":
            merged_excl = tuple(sorted(set(st.excluded) | excluded_colors))
            result_items.append(
                (ord_v, pos, TargetStage(color="*", scope="complement", count=None, excluded=merged_excl, raw_clause=st.raw_clause))
            )
        elif st.color not in excluded_colors:
            result_items.append((ord_v, pos, st))

    if not result_items and excluded_colors and has_complement_head:
        return [TargetStage(color="*", scope="complement", count=None, excluded=tuple(sorted(excluded_colors)), raw_clause=goal)]
    if not result_items:
        result_items = staged

    # Reorder whenever explicit ordinal markers (including "finally"/"last"=99) appear out of sequence
    explicit_ords = [ord_v for ord_v, _, _ in result_items if ord_v is not None]
    if len(explicit_ords) >= 2 and explicit_ords != sorted(explicit_ords):
        result_items.sort(key=lambda x: (x[0] if x[0] is not None else 50, x[1]))

    return [item[2] for item in result_items]
