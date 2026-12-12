"""Bind the requested color and count to the pick-and-place operation."""
import re
from poliact.contracts import NeedObservation
from poliact.perception.color import SATURATED_COLORS


CARDINAL = dict(zip(('one two three four five six seven eight nine ten eleven twelve '
                     'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split(), range(1, 21)))
FREQUENCY = dict(once=1, twice=2, thrice=3)
OBJECT = {'cube', 'block', 'box', 'brick'}
FIXTURE = {'target', 'ring', 'circle', 'disc', 'disk', 'button', 'marker', 'destination', 'pad'}
CYCLE = {'cycle', 'cycles', 'repetitions', 'reps', 'repetition', 'placements', 'picks', 'rounds'}
PRESS = {'press', 'presses', 'push', 'hit', 'tap'}


def resolve(scores, default=None):
    if not scores and default is not None:
        return default
    best = {v for w, v in scores if w == max(scores)[0]}
    if len(best) != 1:
        raise NeedObservation('ambiguous instruction')
    return best.pop()


def instruction(goal):
    words = re.findall(r'[a-z]+|\d+|[.,;]', goal.lower())
    numbers, colors = [], []
    pressing = False
    for i, word in enumerate(words):
        before = words[max(0, i-2):i]
        after = words[i+1:i+4] + ['', '', '']
        # The count can follow the stop clause. Bind it to the latest action,
        # including inflections such as "picked", "placing" and "repeated".
        if word.startswith(('press', 'push', 'hit', 'tap')):
            pressing = True
        if (word.startswith(('pick', 'lift', 'plac', 'repeat', 'mov', 'put', 'transfer', 'drop', 'perform'))
                or word in {'after', 'before', 'until', 'when', 'following', 'once', '.', ';'}):
            if word != 'once' or after[0] in ('you', 'the', 'it', 'all'):
                pressing = False
        if any(k in ('not', 'except', 'excluding') for k in before):
            continue
        if word in SATURATED_COLORS:
            # Prefer the adjective attached to the object over colors of the
            # destination, button or other entities mentioned in the sentence.
            if after[0] in FIXTURE or before[-1:] == ['onto']:
                continue
            direct = after[0] in OBJECT or (set(before) & OBJECT and before[-1] in ('is', 'in'))
            score = 3 if direct else 2 if after[1] in OBJECT else 1
            colors.append((score, word))
        if word == 'once' and after[0] in ('you', 'the', 'it', 'all'):
            continue  # temporal conjunction
        if word in CARDINAL or word in FREQUENCY or word.isdigit():
            n = CARDINAL.get(word) or FREQUENCY.get(word) or int(word)
            if after[0] in CYCLE or after[0] in ('full', 'more') and after[1] in CYCLE:
                score = 4
            elif pressing or after[0] in PRESS:
                continue
            elif after[0] in ('time', 'times', 'x') or word in FREQUENCY:
                score = 3
            else:
                score = 1
            numbers.append((score, n))
    # Singular instructions may omit the count.
    n = resolve(numbers, 1)
    if n < 1:
        raise NeedObservation('invalid repetition count')
    return resolve(colors), n
