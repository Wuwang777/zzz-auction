"""Conditional marginal value of a purchasable clue on matched calibration lots."""

from functools import lru_cache
from pathlib import Path
import json
import numpy as np

from . import DATA_DIR
from .clue_rules import rule, GRADES

ROOT = DATA_DIR


@lru_cache(maxsize=2)
def room_model(entry):
    with np.load(ROOT / f'clue-context-{entry}.npz') as archive:
        return {key: archive[key] for key in archive.files if not key.startswith('coef')}


@lru_cache(maxsize=1)
def prices():
    return {i['id']: i['price'] for i in json.loads((ROOT / 'auction-data-3.4.json').read_bytes())['items']}


def miyabi_reveal_turn(effect):
    if (
        effect.scope in ('C', 'B', 'A')
        and not effect.select
        and (
            effect.measure in ('件数', '占格')
            or (effect.fields and set(effect.fields) <= {'shape', 'q'})
        )
    ):
        return GRADES.index(effect.scope) + 1
    return None


def role_covers(skill, turn, effect):
    if skill == 10 and effect.scope == 'Z' and effect.measure == '件数':
        return True
    if skill == 3 and effect.scope == '收藏纪念' and (
        effect.measure == '件数' or (turn >= 2 and effect.fields == ('shape',))
    ):
        return True
    if skill == 2:
        reveal = miyabi_reveal_turn(effect)
        return reveal is not None and reveal <= turn
    return (
        skill == 8
        and turn >= 4
        and effect.fields == ('q',)
        and effect.scope == '全部'
        and not effect.select
    )


def solved_value(facts):
    whole = facts.get('全部', {})
    return (
        '总价' in whole
        or all(k in whole for k in ('单件均价', '件数'))
        or all(k in whole for k in ('每格均价', '占格'))
    )


def known_state(stats, marks):
    constraints = []
    for s in stats:
        try:
            low = float(s['value'])
            high = float(s.get('upper', low))
            if 0 <= low <= high:
                constraints.append((s['scope'] + '/' + s['kind'], low, high))
        except (KeyError, TypeError, ValueError):
            continue
    floors = {}
    for m in marks:
        w, h = (None, None) if m.get('dashed') else (m.get('w'), m.get('h'))
        for scope in filter(None, ('全部', m.get('q'), m.get('cat'), f'{w * h}格' if w and h else None)):
            for kind, v in (
                ('件数', 1),
                ('占格', w * h if w and h else 1),
                ('总价', prices().get(m.get('id'), 0)),
            ):
                key = scope + '/' + kind
                floors[key] = floors.get(key, 0) + v
    return tuple(sorted(set(constraints))), tuple(sorted((k, v) for k, v in floors.items() if v))


def regress(train_x, train_y, weight, test_x):
    w = weight / weight.sum()
    avg = w @ train_x
    std = np.sqrt(w @ (train_x - avg) ** 2)
    scale = np.maximum(std, 1e-6)
    x = (train_x - avg) / scale
    mean = w @ train_y
    coef = np.linalg.solve(
        (x.T * w) @ x + 0.015 * np.eye(x.shape[1]),
        (x.T * w) @ (train_y - mean),
    )
    return mean + ((test_x - avg) / scale) @ coef


def crossfit(x, y, weight):
    pred = np.empty(len(y))
    for k in (0, 1):
        fit = np.arange(len(y)) % 2 == k
        pred[~fit] = regress(x[fit], y[fit], weight[fit], x[~fit])
    return pred


def payoff(pred, truth, thresholds, step):
    value = np.where(
        pred[:, None] >= thresholds,
        truth[:, None] - thresholds,
        0.25 * np.maximum(0, thresholds - step - truth[:, None]),
    )
    return value.mean(1)


@lru_cache(maxsize=24)
def matched(entry, role, turn, constraints, floors):
    model = room_model(entry)
    truth = model['truth']
    distance = np.zeros(len(truth))
    cols = [model['anchors'][:, role, turn - 1]]
    discrete = np.ones(len(truth), dtype=bool)
    for key, lo, hi in constraints:
        if key not in model:
            continue
        x = model[key].astype(float)
        diff = np.maximum(np.maximum(lo - x, x - hi), 0)
        distance += (diff / max(x.std(), 1)) ** 2
        if lo == hi:
            cols.append(x)
        if key.endswith(('/件数', '/占格', '/最高品质')):
            discrete &= diff == 0
    for key, lo in floors:
        if key in model:
            x = model[key]
            distance += (np.maximum(lo - x, 0) / max(x.std(), 1)) ** 2
    eligible = discrete if discrete.sum() >= 128 else np.ones(len(truth), dtype=bool)
    d = distance[eligible]
    relative = d - d.min()
    bandwidth = max(0.12, np.partition(relative, min(191, len(d) - 1))[min(191, len(d) - 1)])
    weight = np.zeros(len(truth))
    weight[eligible] = np.exp(-np.minimum(60, relative / bandwidth))
    use = np.flatnonzero(weight > 0.0001)
    w = weight[use]
    w /= w.sum()
    x = np.column_stack(cols)[use].astype(float)
    y = truth[use].astype(float)
    base = crossfit(x, y, w)
    return use, x, y, w, base, payoff(base, y, model['thresholds'], model['step'])


@lru_cache(maxsize=768)
def _score(entry, role, turn, state, cid, subtotal, bonus):
    model = room_model(entry)
    ix, x, y, w, base, old_pay = matched(entry, role, turn, *state)
    cols = [x]
    if cid is not None:
        if subtotal and subtotal in model:
            cols.append(model[subtotal][ix, None])
        else:
            cols.append(model[str(cid)][ix])
    if bonus:
        cols.append(model['bonus'][ix])
    after = crossfit(np.column_stack(cols), y, w)
    delta = payoff(after, y, model['thresholds'], model['step']) - old_pay
    gain = w @ delta
    se = np.sqrt(((w * (delta - gain)) ** 2).sum())
    error_reduction = w @ (np.abs(y - base) - np.abs(y - after))
    return max(0, int((gain - se) // 100) * 100), max(0, round(error_reduction))


def price_card(entry, skill, turn, cid, effect, state, facts, *, bonus=False):
    group = facts.get(effect.scope, {})
    pair = {'件数': '单件均价', '单件均价': '件数', '占格': '每格均价', '每格均价': '占格'}
    complement = pair.get(effect.measure)
    subtotal = effect.scope + '/总价' if complement is not None and complement in group and cid is not None else ''
    cap, reduction = _score(entry, skill or 0, max(1, min(4, turn or 1)), state, cid, subtotal, bonus)
    reason = (
        f'可与已知{complement}核算{effect.scope}小计'
        if subtotal
        else ('仅计额外揭示' if cid is None and bonus else '结合当前盘面')
    )
    return cap, reduction, reason
