"""General natural-language parser for target pass count in StopCube instructions."""
from __future__ import annotations

import re

_UNITS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_ORDINAL_UNITS: dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19,
}

_ORDINAL_TENS: dict[str, int] = {
    "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
    "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
}

_MULTIPLIERS: dict[str, int] = {
    "twice": 2,
    "thrice": 3,
}

_PASS_NOUNS: frozenset[str] = frozenset({
    "time", "times", "pass", "passes", "visit", "visits", "crossing", "crossings",
    "arrival", "arrivals", "lap", "laps", "loop", "loops", "cycle", "cycles",
    "turn", "turns", "hit", "hits", "entry", "entries", "reach", "reaches",
})

_BUTTON_WORDS: frozenset[str] = frozenset({"press", "push", "hit", "tap", "click", "button", "switch"})

_CLAUSE_ACTION_VERBS: frozenset[str] = frozenset({
    "wait", "move", "go", "hover", "stage", "position", "watch", "observe",
    "press", "push", "tap", "click", "stop", "let", "allow", "hold", "count",
})

_TARGET_CONTEXT_WORDS: frozenset[str] = frozenset({
    "target", "ring", "mark", "marker", "disc", "disk", "cube", "block",
    "reaches", "reach", "passes", "pass", "crosses", "cross", "arrives",
    "arrive", "visits", "visit", "enters", "enter", "hits", "over",
})

_NEGATION_SINGLE: frozenset[str] = frozenset({
    "not", "never", "ignore", "ignoring", "ignored", "skip", "skipping", "skipped",
    "except", "excluding", "exclude", "excluded", "without", "avoid", "avoiding",
    "dont", "don", "cannot", "cant",
})

_NEGATION_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("instead", "of"),
    ("rather", "than"),
    ("do", "not"),
    ("other", "than"),
    ("apart", "from"),
})

_CLAUSE_BREAKERS: frozenset[str] = frozenset({",", ";", ".", "!", "?", "but", "then", "however", "whereas", "while"})
_SUBORDINATE_BREAKERS: frozenset[str] = frozenset({"when", "until", "once", "after", "before", "whenever"})


def _tokenize_with_punct(text: str) -> list[str]:
    """Tokenize into lowercase words, digit-ordinals, digits, and clause-boundary punctuation."""
    cleaned = text.lower().replace("'", "").replace("-", " ")
    return re.findall(r"\d+(?:st|nd|rd|th)\b|[a-z]+|\d+|[,;.!?]", cleaned)


def _negated_token_mask(tokens: list[str]) -> list[bool]:
    """Mark tokens inside negated/excluded clauses (e.g. 'not the 1st', 'ignoring the first and second passes')."""
    n = len(tokens)
    neg = [False] * n
    in_neg = False
    neg_has_content = False
    i = 0
    while i < n:
        tok = tokens[i]
        # Check two-word negation triggers ("instead of", "rather than", "do not")
        if i + 1 < n and (tok, tokens[i + 1]) in _NEGATION_BIGRAMS:
            in_neg = True
            neg_has_content = False
            neg[i] = True
            neg[i + 1] = True
            i += 2
            continue
        if tok in _NEGATION_SINGLE:
            in_neg = True
            neg_has_content = False
            neg[i] = True
            i += 1
            continue
        if in_neg:
            # Break negation scope at punctuation, contrastive/sequential conjunctions,
            # subordinate starters once the negated clause has content ("ignoring the 1st pass when ..."),
            # or a fresh positive imperative clause ("... and press on the 3rd").
            if tok in _CLAUSE_BREAKERS:
                in_neg = False
                neg_has_content = False
            elif tok in _SUBORDINATE_BREAKERS and neg_has_content:
                in_neg = False
                neg_has_content = False
            elif tok in ("press", "push", "hit", "tap", "click", "stop", "activate") and i > 0 and tokens[i - 1] in ("and", ",", ";", "but", "then"):
                in_neg = False
                neg_has_content = False
            else:
                neg[i] = True
                if tok not in ("the", "a", "an", "its", "this", "that", "to", "on", "at", "for", "of"):
                    neg_has_content = True
        i += 1
    return neg


def _extract_mentions(tokens: list[str], neg_mask: list[bool]) -> list[tuple[int, int, int, str]]:
    """Extract all non-negated numeric mentions as (start_idx, end_idx, value, kind)."""
    mentions: list[tuple[int, int, int, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        if neg_mask[i]:
            i += 1
            continue
        tok = tokens[i]
        # 1. Digit ordinal ("1st", "3rd", "12th")
        m_ord = re.fullmatch(r"(\d+)(?:st|nd|rd|th)", tok)
        if m_ord:
            val = int(m_ord.group(1))
            if val >= 1:
                mentions.append((i, i + 1, val, "ordinal"))
            i += 1
            continue
        # 2. Compound word ordinal ("twenty first")
        if tok in _TENS and i + 1 < n and not neg_mask[i + 1] and tokens[i + 1] in _ORDINAL_UNITS:
            mentions.append((i, i + 2, _TENS[tok] + _ORDINAL_UNITS[tokens[i + 1]], "ordinal"))
            i += 2
            continue
        if tok in _ORDINAL_TENS:
            mentions.append((i, i + 1, _ORDINAL_TENS[tok], "ordinal"))
            i += 1
            continue
        if tok in _ORDINAL_UNITS:
            mentions.append((i, i + 1, _ORDINAL_UNITS[tok], "ordinal"))
            i += 1
            continue
        # 3. Multipliers ("twice", "thrice")
        if tok in _MULTIPLIERS:
            mentions.append((i, i + 1, _MULTIPLIERS[tok], "multiplier"))
            i += 1
            continue
        # 4. Plain digits
        if tok.isdigit():
            val = int(tok)
            if val >= 1:
                mentions.append((i, i + 1, val, "cardinal"))
            i += 1
            continue
        # 5. Compound word cardinals ("twenty three", "five")
        if tok in _TENS and i + 1 < n and not neg_mask[i + 1] and tokens[i + 1] in _UNITS:
            mentions.append((i, i + 2, _TENS[tok] + _UNITS[tokens[i + 1]], "cardinal"))
            i += 2
            continue
        if tok in _TENS:
            mentions.append((i, i + 1, _TENS[tok], "cardinal"))
            i += 1
            continue
        if tok in _UNITS:
            mentions.append((i, i + 1, _UNITS[tok], "cardinal"))
            i += 1
            continue
        i += 1
    return mentions


def parse_target_pass_count(goal: str) -> int:
    """Extract the instructed target pass count K >= 1 from a free-form goal string.

    Handles word/digit ordinals, multipliers, and cardinals while filtering out
    negated/excluded clauses ('not the 1st', 'ignoring the first and second passes'),
    discourse sequencers ('First wait until ... 3 times, then press'), and button-press
    counts ('press the button 1 time when ... 4 times').
    """
    text = str(goal or "").strip()
    if not text:
        return 1

    tokens = _tokenize_with_punct(text)
    if not tokens:
        return 1
    neg_mask = _negated_token_mask(tokens)
    mentions = _extract_mentions(tokens, neg_mask)
    if not mentions:
        return 1

    scored: list[tuple[int, int, int]] = []
    n = len(tokens)
    for s_idx, e_idx, val, kind in mentions:
        prev1 = tokens[s_idx - 1] if s_idx > 0 else ""
        prev2 = tokens[s_idx - 2] if s_idx > 1 else ""
        next1 = tokens[e_idx] if e_idx < n else ""
        next2 = tokens[e_idx + 1] if e_idx + 1 < n else ""

        score = 0
        # Discourse sequencer detection: "First wait...", "First, wait...", "Second, press..."
        is_discourse_seq = (
            kind == "ordinal"
            and prev1 in ("", ",", ";", ".", "and", "then")
            and (next1 in _CLAUSE_ACTION_VERBS or (next1 == "," and next2 in _CLAUSE_ACTION_VERBS))
        )
        if is_discourse_seq:
            score -= 8

        # Strong binding to a pass/visit/time noun ("fifth time", "3rd pass", "3 times", "pass 4")
        if next1 in _PASS_NOUNS or prev1 in _PASS_NOUNS or (next1 in ("of", "to") and next2 in _PASS_NOUNS):
            score += 6
        elif kind == "multiplier":
            # "twice" / "thrice" inherently carries a "times" noun
            score += 6

        # Determiner + ordinal ("on the 3rd", "for the fifth")
        if kind == "ordinal" and prev1 in ("the", "its", "their", "his", "her"):
            score += 2

        # Context window: cube/target arrival clause vs button-press clause
        local_before = tokens[max(0, s_idx - 6) : s_idx]
        local_after = tokens[e_idx : min(n, e_idx + 4)]
        if any(w in _TARGET_CONTEXT_WORDS for w in local_before + local_after):
            score += 2

        # Penalize "press the button 1 time" / "push button once/one time"
        near_before = tokens[max(0, s_idx - 4) : s_idx]
        if val == 1 and kind == "cardinal" and any(w in _BUTTON_WORDS for w in near_before):
            score -= 5

        # Slight tie-break in favor of explicit ordinals/multipliers when equally bound
        if kind in ("ordinal", "multiplier") and not is_discourse_seq:
            score += 1

        scored.append((score, s_idx, val))

    # Highest score wins; on exact ties prefer the later positive mention (cube clause)
    scored.sort(key=lambda item: (item[0], item[1]))
    best_score, _, best_val = scored[-1]
    if best_score < -3:
        return 1
    return max(1, int(best_val))
