"""Own-seat evidence used to condition the trained marginal return of the next clue."""

from functools import lru_cache
from pathlib import Path
import numpy as np

from . import DATA_DIR
from .clue_rules import CATEGORIES

FIELDS = {'shape': 1, 'q': 2, 'cat': 4, 'id': 8}


def family(effect):
    if effect.measure in ('件数', '占格'):
        return 1
    if effect.measure:
        return 2
    return 3 if 'id' in effect.fields else 4


def context_features(cap, used, packed, outer, seen, graded, identified, facts, picks, last, public, counted):
    cap = np.maximum(cap, 1)
    parts = np.broadcast_arrays(
        used / cap,
        packed / cap,
        outer / cap,
        graded / np.maximum(seen, 1),
        identified / np.maximum(seen, 1),
        np.minimum(facts, 10) / 10,
        np.minimum(picks, 10) / 10,
        *[np.asarray(last) == i for i in range(1, 5)],
        public,
        *np.asarray(counted).T,
    )
    return np.stack(parts, axis=-1)


@lru_cache(maxsize=3)
def sequence_bank(entry):
    path = DATA_DIR / f'clue-order-{entry}.npz'
    with np.load(path, allow_pickle=False) as archive:
        model = {k: archive[k] for k in ('card_ids', 'coef', 'center', 'scale', 'reliability')}
    model['indices'] = {int(cid): i for i, cid in enumerate(model['card_ids'])}
    return model


@lru_cache(maxsize=96)
def sequence_returns(state, skill, turn, picks, last, public):
    tiles, facts, _, rows, _, space, _, entry = state
    used = space.used if space else 0
    packed = sum(space.right_edges) if space else 0
    outer = sum(space.outer_edges) if space else 0
    known = sum(lo == hi and not key.endswith('/隐藏件数') for key, lo, hi in facts)
    context = context_features(
        12 * (rows or 10),
        used,
        packed,
        outer,
        len(tiles),
        sum(bool(t[2]) for t in tiles),
        sum(bool(t[-1]) for t in tiles),
        known,
        picks,
        last,
        public,
        [any(k == cat + '/件数' and lo == hi for k, lo, hi in facts) for cat in CATEGORIES],
    )
    model = sequence_bank(entry)
    center = model['center'][skill, turn - 1]
    scale = model['scale'][skill, turn - 1]
    standardized = np.clip((context - center) / scale, -3, 3)
    coef = model['coef'][skill, turn - 1]
    predicted = coef[:, 0] + coef[:, 1:] @ standardized
    weight = model['reliability'][skill, turn - 1]
    return {k: (max(0.0, float(predicted[i])), float(weight[i])) for k, i in model['indices'].items()}
