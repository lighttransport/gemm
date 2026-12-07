"""VLM pairwise judging: random A/B order, ask twice (swapped), keep only consistent answers."""
import itertools

import numpy as np


def parse_ab(text):
    t = (text or '').strip().upper()
    if t.startswith('A'):
        return 'A'
    if t.startswith('B'):
        return 'B'
    return None


def compare(ask_pair, target, x, y, question, rng):
    """ask_pair(target, imgA, imgB, question) -> text. Returns 'x', 'y' or None (inconsistent/unparseable)."""
    first_x = bool(rng.integers(2))
    a1 = parse_ab(ask_pair(target, x if first_x else y, y if first_x else x, question))
    a2 = parse_ab(ask_pair(target, y if first_x else x, x if first_x else y, question))
    if a1 is None or a2 is None:
        return None
    w1 = ('x' if a1 == 'A' else 'y') if first_x else ('y' if a1 == 'A' else 'x')
    w2 = ('y' if a2 == 'A' else 'x') if first_x else ('x' if a2 == 'A' else 'y')
    return w1 if w1 == w2 else None


def tournament(ask_pair, target, images, question, seed=0, log=None):
    """Round-robin among candidate images. Returns win counts (ties/inconsistent give nothing)."""
    rng = np.random.default_rng(seed)
    wins = np.zeros(len(images))
    consistent = total = 0
    for i, j in itertools.combinations(range(len(images)), 2):
        r = compare(ask_pair, target, images[i], images[j], question, rng)
        total += 1
        if r is not None:
            consistent += 1
            wins[i if r == 'x' else j] += 1
        if log:
            log('pair', i=i, j=j, winner=None if r is None else (i if r == 'x' else j))
    return wins, (consistent / total if total else 1.0)
