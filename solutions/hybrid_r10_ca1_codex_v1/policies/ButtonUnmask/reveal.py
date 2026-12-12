"""Bind ordered requests to spatial observations of blocks and covers."""
import re
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment


COLORS = r'\b(red|green|blue|yellow|orange|purple|black|white|gray)\b'
NUMBERS = {'two': 2, 'both': 2, 'three': 3, 'four': 4, 'five': 5}


def requests(goal):
    words = goal.lower().replace('grey', 'gray')
    result = []
    end = 0
    excluded = False
    for match in re.finditer(COLORS, words):
        between = words[end:match.start()]
        end = match.end()
        # Exclusions carry across coordinated lists until a new instruction.
        clauses = re.split(r'[.;]|\b(?:then|next|finally|followed by|but|instead)\b', between)
        prefix = clauses[-1]
        if len(clauses) > 1 or re.search(r'\b(?:lift|raise|pick|grab|take)\b', prefix):
            excluded = False
        if re.search(r'\b(?:not|except|ignore|excluding|skip|avoid|never|without)\b', prefix):
            excluded = True
        if excluded or re.match(r'\s+(button|switch)\b', words[end:]):
            continue
        prefix = prefix.split(',')[-1]
        plural = (re.search(r'\b(all|every|each|containers|boxes|lids)\b', prefix)
                  or re.match(r'\s+(cubes|blocks|objects|ones|covers)\b', words[end:]))
        counts = re.findall(r'\b(?:both|two|three|four|five|\d+)\b', prefix)
        count = None if plural else 1
        if counts:
            token = counts[-1]
            count = int(token) if token.isdigit() else NUMBERS[token]
        result.append((match.group(), count))
    return result


class Reveal:
    def __init__(self, table, goal):
        self.table = table
        self.order = requests(goal)
        self.wanted = {c for c, _ in self.order}
        self.samples = []
        self.last_change = 0.
        self.covered = []
        self.weight = {}

    def observe(self, obs):
        cubes, faces = self.table.read(obs)
        now = obs.ref.time_s
        for f in cubes:
            # Achromatic patches at the edge of a visible handle are often
            # its lower tier. Do not erase later reveals at the same location.
            if f.color in ('white', 'gray', 'black') and self.table.near(faces, f.xy):
                continue
            if f.quality > 0:
                # Preserve contrary evidence, including distractors. Request
                # scope only affects the wait decision and the final selection.
                self.samples.append(f)
                if f.color in self.wanted:
                    self.last_change = now
        for f in sorted(faces, key=lambda f: -f.quality):
            old = self.table.near(self.covered, f.xy)
            if old is None:
                self.last_change = now
                self.covered.append(f)
                self.weight[f] = f.quality**2
            else:
                # Fuse static centres over time. A single square-looking
                # fragment should not displace a repeatedly seen handle.
                self.weight[old] += f.quality**2
                old.xy = old.xy + (f.xy - old.xy) * (f.quality**2 / self.weight[old])
                old.seen = now
                if old.quality < f.quality:
                    old.z, old.width, old.yaw, old.quality = f.z, f.width, f.yaw, f.quality

    def unconfirmed(self, inspected=(), missing=False):
        """Prioritize a visible color without its cover, then the converse."""
        for f in sorted(self.samples, key=lambda s: -s.quality):
            if f.color in self.wanted and not self.table.near(inspected, f.xy):
                lid = self.table.near(self.covered, f.xy)
                if lid is None or lid.seen <= f.seen:
                    return f
        if missing:
            identified = {lid for lid, _ in self.evidence()}
            for lid in sorted(self.covered, key=self.weight.get, reverse=True):
                if lid not in identified and not self.table.near(inspected, lid.xy):
                    return lid
        return None

    def evidence(self):
        result = []
        for lid in self.covered:
            by_time = {}
            nearby = [(f, np.linalg.norm(f.xy - lid.xy) / lid.width) for f in self.samples]
            nearby = [(f, d) for f, d in nearby if d < .78]
            # A partial ledge can also look square. When two layers appear
            # at a site, the wider upper tier belongs to the cover. Compare
            # all colors on the actual block layer, including distractors.
            base = min((f.z for f, d in nearby if d < .5 and f.quality > .5), default=lid.z)
            for f, distance in nearby:
                if f.width > lid.width and f.z > base + .25 * lid.width:
                    continue
                score = f.quality * np.exp(-.5 * (distance / .23)**2)
                if f.seen not in by_time or score > by_time[f.seen][0]:
                    by_time[f.seen] = score, f.color
            # Only one color vote per timestamp regardless of view count.
            if not by_time:
                continue
            votes = Counter()
            for score, name in by_time.values():
                votes[name] += score
            total = sum(votes.values())
            support = {}
            for name, score in votes.items():
                last = max(t for t, (_, c) in by_time.items() if c == name)
                if lid.seen > last:
                    share = score / total
                    strong = score > .35 and share > .7
                    support[name] = (strong, share * score / (1 + score))
            if support:
                result.append((lid, support))
        return result

    def bindings(self, final=False):
        # Match the full request jointly. Use direct color observations first
        # and resolve remaining forced identities by exclusion below.
        sites = self.evidence()
        selected = {}
        slots = [c for c, n in self.order for _ in range(min(n or 1, len(self.covered)))]
        if final and sites:
            values = np.zeros((len(slots), len(sites)))
            # Lexicographic priorities: fill requested slots, retain strong
            # confirmations, then maximize the bounded evidence score.
            unit = len(slots) + 1
            for j, (_, support) in enumerate(sites):
                for i, name in enumerate(slots):
                    if name in support:
                        strong, score = support[name]
                        values[i, j] = unit**2 + unit * strong + score
            rows, cols = linear_sum_assignment(-values)
            selected = {j: slots[i] for i, j in zip(rows, cols) if values[i, j] > 0}
        result = []
        for j, (lid, support) in enumerate(sites):
            # Additional members of a plural group retain their own identity.
            name = selected.get(j, max(support, key=support.get))
            strong, score = support[name]
            if strong or final:
                result.append((name, lid.xy.copy(), score, strong))
        if final:
            # A missing reveal leaves the *color* uncertain. After inspection
            # reserve clear, unlabelled handles for the unfilled requests in
            # instruction order. Prefer well-resolved, repeatedly seen squares
            # and never consume a known distractor or reuse a reserved handle.
            assigned = Counter(name for name, *_ in result)
            identified = {lid for lid, _ in sites}
            unknown = sorted((lid for lid in self.covered if lid not in identified),
                             key=lambda lid: (lid.quality, self.weight[lid]), reverse=True)
            for name in slots:
                if assigned[name]:
                    assigned[name] -= 1
                elif unknown:
                    lid = unknown.pop(0)
                    result.append((name, lid.xy.copy(), 0., False))
        result.sort(key=lambda r: (r[3], r[2]), reverse=True)
        return [row[:3] for row in result]

    def plan(self, allow_prefix=False):
        available = self.bindings(final=allow_prefix)
        plan = []
        for color, count in self.order:
            matches = [s for s in available if s[0] == color]
            chosen = matches[:count]
            if chosen:
                plan.append((color, [m[1] for m in chosen]))
            if len(matches) < (count or 1):
                return plan if allow_prefix else []
            available = [s for s in available if all(s is not item for item in chosen)]
        return plan
