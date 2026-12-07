"""Evidence-only warehouse bounds, conditional price forecasts and marginal information."""

from functools import lru_cache
from typing import NamedTuple
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import highspy
import numpy as np

from . import DATA_DIR
from .clue_context import known_state, role_covers, miyabi_reveal_turn, regress, crossfit, payoff
from .clue_prices import covered
from .clue_rules import GRADES, CATEGORIES, rule, reveals_more, personal_exhausted, novelty
from .clue_sequence import sequence_returns, family
from .calculator_rooms import ROOMS, USUAL_TOP, tail_weight, red_count_weight
from .calculator_trials import (
    HIGH_VALUE_CATEGORY_GOLD_RED,
    rounded_price_ticks,
    compatible_trials,
    partial_trials,
    board_profiles,
    residual_pools,
    counted_price_trials,
    CATEGORY,
)
from .calculator_space import (
    DEFAULT_EMPTY_CELLS,
    SHAPES,
    Layout,
    layout,
    candidate_indices,
    weighted_item_value,
    closed_last_rows,
    pocket_items,
    covered_layouts,
    bottom_empty_weight,
    row_mask,
    constrain_outlines,
)
from .auction_policy import price_grid
from .calculator_pockets import outline_pockets

ROOT = DATA_DIR
ATLAS = json.loads((ROOT / 'auction-data-3.4.json').read_bytes())
ITEMS = ATLAS['items']
TEXT = {r['id']: r['text'] for r in ATLAS['clues']}
ROLES = {r['name']: r['skill'] for r in ATLAS['agents']}
GRADE_MAX = {g: max(a['price'] for a in ITEMS if a['q'] == g) for g in GRADES}
FORECAST_TOLERANCE_PCT = 10
RICH_ROOM_ENTRY = 100000
LOW_GOLD_BANK = '100000-low-gold'
SMALL_PURPLE_INDUSTRIAL = '工业物资（1～2 格紫色）'
HIGH_VALUE_COUNT = ('件数', '收藏纪念和音像文件金红')
BLUE_GREEN_COUNT = ('件数', '蓝绿')
GREEN_AUDIO_COUNT = ('件数', '绿色音像文件')
WARNING_COUNT_MASKS = {
    HIGH_VALUE_COUNT: HIGH_VALUE_CATEGORY_GOLD_RED,
    BLUE_GREEN_COUNT: np.array([item['q'] in ('B', 'C') for item in ITEMS]),
    GREEN_AUDIO_COUNT: np.array([item['q'] == 'C' and item['cat'] == '音像文件' for item in ITEMS]),
}
HIGH_CABIN_PURPLES = frozenset((4360001, 4360046, 4151039, 4151045, 4151012, 4151050))
CAUTION_GOLDS = frozenset((4150006, 4150004, 4200101))


@lru_cache(maxsize=1024)
def tile_indices(tile):
    w, h, q, cat = tile[:4]
    pool = candidate_indices(w, h, q, cat, tile[-1], tile[4] if len(tile) >= 6 else ())
    allowed = set(tile[5]) if len(tile) == 7 else set()
    if allowed:
        return tuple(i for i in pool if ITEMS[i]['id'] in allowed)
    return pool


@lru_cache(maxsize=1024)
def tile_count_scopes(tile):
    candidates = tile_indices(tile)
    if not candidates:
        return None
    scopes = [{ITEMS[i]['q'], ITEMS[i]['cat'], f"{ITEMS[i]['w'] * ITEMS[i]['h']}格"} for i in candidates]
    return (set.intersection(*scopes), set.union(*scopes))


@lru_cache(maxsize=48)
def board_count_limits(state):
    tiles, facts, _, rows, _, space, _, _ = state
    if not tiles or not space:
        return {}
    scopes = [tile_count_scopes(t) for t in tiles]
    if any(s is None for s in scopes):
        return {}
    free = 12 * rows - space.used
    extra = min([free] + [int(hi) - len(tiles) for key, _, hi in facts if key == '全部/件数'])
    if space.covered_count == len(tiles):
        extra = 0
    hidden_caps = {key.split('/')[0]: int(hi) for key, _, hi in facts if key.endswith('/隐藏件数')}
    room_shapes = dict(zip(SHAPES, space.free_caps))
    by_scope = {}
    for item in ITEMS:
        shape = (item['w'], item['h'])
        if not room_shapes.get(shape, 0):
            continue
        for scope in (item['q'], item['cat'], f"{shape[0] * shape[1]}格"):
            by_scope.setdefault(scope, set()).add(shape)
    result = {}
    sizes = tuple(sorted({f'{w * h}格' for w, h in SHAPES}))
    for scope in (*GRADES, *CATEGORIES, *sizes):
        certain = sum(scope in required for required, _ in scopes)
        possible = sum(scope in allowed for _, allowed in scopes)
        shapes = by_scope.get(scope, ())
        hidden = min(
            extra,
            hidden_caps.get(scope, extra),
            sum(room_shapes[s] for s in shapes),
            free // min((w * h for w, h in shapes), default=free + 1),
        )
        result[scope] = (certain, possible + max(0, hidden))
    minimums = {key.split('/')[0]: int(math.ceil(lo)) for key, lo, _ in facts if key.endswith('/件数')}
    for family in (GRADES, CATEGORIES, sizes):
        lower = {s: max(result[s][0], minimums.get(s, 0)) for s in family}
        spare = len(tiles) + extra - sum(lower.values())
        if spare < 0:
            continue
        for s in family:
            lo, hi = result[s]
            result[s] = (lo, min(hi, lower[s] + spare))
    return result


@lru_cache(maxsize=1024)
def tile_prices(tile):
    return frozenset((ITEMS[i]['q'], ITEMS[i]['price']) for i in tile_indices(tile))


def tile_key(m):
    return (
        0 if m.get('dashed') else m.get('w') or 0,
        0 if m.get('dashed') else m.get('h') or 0,
        m.get('q') or '',
        m.get('cat') or '',
        tuple(m.get('excluded_cats', ())),
        tuple(m.get('possible_ids', ())),
        m.get('id') or 0,
    )


@lru_cache(maxsize=256)
def outline_grade(w, h, cat):
    grades = {ITEMS[i]['q'] for i in candidate_indices(w, h, '', cat, 0)}
    return grades.pop() if len(grades) == 1 else ''


def resolve_outline_grade(m):
    if m.get('q') or not m.get('w') or not m.get('h') or not m.get('cat') or m.get('dashed') or m.get('confirmed_dashed'):
        return m
    grade = outline_grade(m['w'], m['h'], m['cat'])
    return dict(m, q=grade, catalog_grade=True) if grade else m


@lru_cache(maxsize=1024)
def catalog_supports(w, h, q, category, item_id):
    return any(
        (not w or w == a['w'])
        and (not h or h == a['h'])
        and (not q or q == a['q'])
        and (not category or category == a['cat'])
        and (not item_id or item_id == a['id'])
        for a in ITEMS
    )


def usable_marks(marks):
    return [
        m
        for m in marks
        if catalog_supports(
            0 if m.get('dashed') else m.get('w'),
            0 if m.get('dashed') else m.get('h'),
            m.get('q'),
            m.get('cat'),
            m.get('id'),
        )
    ]


def model_file(entry):
    filename = f'calculator-{entry}.npz' if entry in ROOMS or entry == LOW_GOLD_BANK else 'calculator-model.npz'
    return ROOT / filename


@lru_cache(maxsize=5)
def catalog_weights(entry):
    with np.load(model_file(entry)) as z:
        weights = z['item_weight'].copy()
    for grade in ('S', 'Z'):
        indices = np.array([i for i, item in enumerate(ITEMS) if item['q'] == grade])
        prices = np.array([ITEMS[i]['price'] for i in indices])
        weights[indices[prices >= np.quantile(prices, 0.75)]] *= 1.2
    return weights


@lru_cache(maxsize=5)
def bank(entry=0):
    with np.load(model_file(entry)) as z:
        model = {k: z[k] for k in z.files if k != 'item_weight' and not k.startswith('coef')}
    model['item_weight'] = catalog_weights(entry)
    for kind in ('件数', '占格'):
        model['金红/' + kind] = model['S/' + kind] + model['Z/' + kind]
    return model


def room_count_limits(state):
    _, facts, floors, _, _, _, _, entry = state
    if entry not in ROOMS:
        return ()
    limits = []
    for grade, (usual_lo, usual_hi) in zip('SZ', ROOMS[entry][1:]):
        key = grade + '/件数'
        lo, hi = dict(floors).get(key, 0), 144
        for scope, a, b in facts:
            if scope == key:
                lo, hi = max(lo, math.ceil(a)), min(hi, math.floor(b))
            if scope == '全部/最高品质' and a == b == GRADES.index(grade):
                lo = max(lo, 1)
        if lo <= usual_hi and hi >= usual_lo:
            lo, hi = max(lo, usual_lo), min(hi, usual_hi)
        limits.append((lo, hi))
    return tuple(limits)


def sample_key(state):
    entry = state[-1]
    if entry not in ROOMS:
        return 0
    gold, red = room_count_limits(state)
    usual_gold, usual_red = ROOMS[entry][1:]
    if red[0] <= usual_red[1] and red[1] >= usual_red[0]:
        if gold[0] <= usual_gold[1] and gold[1] >= usual_gold[0]:
            return entry
        if entry == RICH_ROOM_ENTRY and gold[1] < usual_gold[0]:
            return LOW_GOLD_BANK
    return 0


PEAK_MEASURES = ('全部/最高品质单件占格', '全部/最高品质单价')


def possible_peak_ranks(tiles, facts):
    low = max((GRADES.index(t[2]) for t in tiles if t[2]), default=0)
    high = len(GRADES) - 1
    for key, a, b in facts:
        if key == '全部/最高品质':
            low = max(low, math.ceil(a))
            high = min(high, math.floor(b))
        scope, kind = key.split('/')
        if scope in tuple(GRADES) and a > 0 and kind in ('件数', '占格', '总价', '单件均价', '每格均价'):
            low = max(low, GRADES.index(scope))
    return range(low, high + 1)


class BoardProjection(NamedTuple):
    low: int
    high: int
    high_value_count: float


class PriorTarget(NamedTuple):
    entry: int | str
    cells: float
    grade_counts: tuple
    shapes: tuple = ()
    quantile: float | None = None
    singles: int = 0


def catalog_projection(lp, pools, items, price, area, quality, target, facts, free_caps):
    n = len(items)
    all_cols = np.arange(n, dtype=np.int32)
    lp.changeColsCost(n, all_cols, np.zeros(n))

    def prefer(cols, coeff, lo, hi, cost):
        start = lp.getNumCol()
        lp.addVars(2, np.zeros(2), np.full(2, highspy.kHighsInf))
        slack = np.array([start, start + 1], dtype=np.int32)
        lp.changeColsCost(2, slack, np.full(2, cost))
        lp.addRow(lo, hi, len(cols) + 2, np.append(cols, slack), np.append(coeff, [1.0, -1.0]))

    prefer(all_cols, area, target.cells, target.cells, 1.0)
    for grade, (lo, hi) in zip('SZ', target.grade_counts):
        cols = all_cols[quality[items] == grade]
        prefer(cols, np.ones(len(cols)), lo, hi, 1.0)
    weights = catalog_weights(target.entry)
    available = {shape for shape, cap in zip(SHAPES, free_caps) if cap}
    hidden = tuple(i for i in pools[0] if not free_caps or (ITEMS[i]['w'], ITEMS[i]['h']) in available)
    slots, hidden = residual_pools(tuple(tuple(map(int, p)) for p in pools[1:]), facts, hidden)
    if any(not pool for pool in slots):
        return None

    def table_price(values, prior):
        if target.quantile is None:
            return np.average(values, weights=prior)
        return weighted_quantiles(values, prior / prior.sum(), [target.quantile])[0]

    shape_mix = dict(target.shapes)
    start = 0
    for j, (source, eligible) in enumerate(zip(pools, (hidden, *slots))):
        cols = all_cols[start:start + len(source)]
        start += len(source)
        keep = np.isin(source, eligible)
        banned = cols[~keep]
        if len(banned):
            lp.changeColsBounds(len(banned), banned, np.zeros(len(banned)), np.zeros(len(banned)))
        cols = cols[keep]
        if not len(cols):
            continue
        ids = items[cols]
        prior = weights[ids].astype(float)
        if j:
            conditioned = shape_mix.get(j - 1)
            if conditioned:
                proportions = dict(conditioned)
                shapes = [(ITEMS[i]['w'], ITEMS[i]['h']) for i in ids]
                for shape in set(shapes):
                    sel = np.array([s == shape for s in shapes])
                    prob = proportions.get(shape, 0.0)
                    prior[sel] *= prob / prior[sel].sum()
                expected_area = np.average(area[cols], weights=prior)
                prefer(cols, area[cols] - expected_area, 0.0, 0.0, 1.0)
            mean = table_price(price[cols], prior)
            if np.ptp(price[cols]):
                prefer(cols, price[cols] - mean, 0.0, 0.0, 1 / max(mean, 1.0))
            continue
        if target.singles:
            singles = cols[area[cols] == 1]
            lp.addRow(target.singles, highspy.kHighsInf, len(singles), singles, np.ones(len(singles)))
        categories = CATEGORY[ids]
        for cat in np.unique(categories):
            sel = categories == cat
            group = cols[sel]
            fraction = prior[sel].sum() / prior.sum()
            if fraction < 1.0:
                prefer(cols, sel.astype(float) - fraction, 0.0, 0.0, 1.0)
            group_prior = prior[sel]
            grades = quality[items[group]]
            for grade in np.unique(grades):
                same_grade = grades == grade
                share = group_prior[same_grade].sum() / group_prior.sum()
                if share < 1.0:
                    prefer(group, same_grade.astype(float) - share, 0.0, 0.0, 1.0)
                grade_group = group[same_grade]
                grade_prior = group_prior[same_grade]
                for cells in np.unique(area[grade_group]):
                    same_size = area[grade_group] == cells
                    size_share = grade_prior[same_size].sum() / grade_prior.sum()
                    if size_share < 1.0:
                        prefer(grade_group, same_size.astype(float) - size_share, 0.0, 0.0, 1.0)
                    members = grade_group[same_size]
                    mean = table_price(price[members], grade_prior[same_size])
                    if not np.ptp(price[members]):
                        continue
                    prefer(members, price[members] - mean, 0.0, 0.0, 1 / max(mean, 1.0))
    lp.run()
    if lp.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    amounts = np.asarray(lp.getSolution().col_value[:n])
    total = round(amounts @ price) * 50
    return BoardProjection(total, total, float(amounts @ HIGH_VALUE_CATEGORY_GOLD_RED[items]))


@lru_cache(maxsize=384)
def bounds(tiles, constraints, rows, free_caps=(), require_lower_grade=False, remaining='any', check_only=False, metric='price'):
    peak = None
    if any(key in PEAK_MEASURES for key, _, _ in constraints):
        ranks = possible_peak_ranks(tiles, constraints)
        if not ranks:
            return False if check_only else None
        if len(ranks) > 1:
            branches = []
            for rank in ranks:
                result = bounds(
                    tiles,
                    (*constraints, ('全部/最高品质', rank, rank)),
                    rows,
                    free_caps,
                    require_lower_grade,
                    remaining,
                    check_only,
                    metric,
                )
                if check_only and result:
                    return True
                if result:
                    branches.append(result)
            if check_only:
                return False
            if not branches:
                return None
            if isinstance(metric, PriorTarget):
                low = min(branches, key=lambda b: b.low)
                high = max(branches, key=lambda b: b.high)
                return BoardProjection(low.low, high.high, (low.high_value_count + high.high_value_count) / 2)
            return (
                min(b[0] for b in branches),
                None if any(b[1] is None for b in branches) else max(b[1] for b in branches),
            )
        peak = ranks[0]
    q = np.array([a['q'] for a in ITEMS])
    cat = np.array([a['cat'] for a in ITEMS])
    price = np.array([a['price'] / 50 for a in ITEMS])
    w = np.array([a['w'] for a in ITEMS])
    h = np.array([a['h'] for a in ITEMS])
    pools = [np.arange(len(ITEMS))]
    for tile in tiles:
        ix = np.asarray(tile_indices(tile), dtype=int)
        if not len(ix):
            return None
        pools.append(ix)
    items = np.concatenate(pools)
    n = len(items)
    idx = np.arange(n, dtype='int32')
    p = price[items]
    area = (w * h)[items]
    ones = np.ones(n)
    inf = highspy.kHighsInf
    lp = highspy.Highs()
    lp.setOptionValue('output_flag', False)
    lp.setOptionValue('threads', 1)
    objective = area if metric == 'area' else p
    count_metric = isinstance(metric, tuple) and metric[:1] == ('件数',)
    if count_metric and metric in WARNING_COUNT_MASKS:
        objective = WARNING_COUNT_MASKS[metric][items].astype(float)
    elif metric in (SMALL_PURPLE_INDUSTRIAL, ('件数', SMALL_PURPLE_INDUSTRIAL)):
        selected = (cat[items] == '工业物资') & (q[items] == 'A') & (area <= 2)
        objective = selected.astype(float) if count_metric else p * selected
    elif count_metric and metric[1].endswith('格') and metric[1][:-1].isdigit():
        objective = (area == int(metric[1][:-1])).astype(float)
    elif count_metric:
        objective = ((q if metric[1] in GRADES else cat)[items] == metric[1]).astype(float)
    elif isinstance(metric, tuple) and not isinstance(metric, PriorTarget):
        objective = p * np.isin(cat[items], metric)
    lp.addVars(n, np.zeros(n), np.full(n, inf))
    lp.changeColsCost(n, idx, objective)

    def add(lo, hi, mask, coeff=ones):
        cols = idx[mask]
        lp.addRow(lo, hi, len(cols), cols, coeff[mask])

    all_items = np.ones(n, bool)
    add(1, inf, all_items)
    if peak is not None:
        add(0, 0, np.isin(q[items], list(GRADES[peak + 1:])))
    if require_lower_grade:
        add(1, inf, np.isin(q[items], list('CBA')))
    if remaining != 'any':
        unresolved = np.concatenate([
            np.ones(len(pools[0]), bool),
            *(np.full(len(pool), np.ptp(price[pool]) > 0) for pool in pools[1:]),
        ])
        if remaining == 'single':
            if sum(np.ptp(price[pool]) > 0 for pool in pools[1:]) > 1:
                return None
            add(0, 1, unresolved)
        else:
            below_top = price < np.array([GRADE_MAX[g] / 50 for g in q])
            add(1, inf, unresolved & below_top[items])
    if rows:
        add(0, 12 * rows, all_items, area)
    for (sw, sh), limit in zip(SHAPES, free_caps):
        hidden = (idx < len(ITEMS)) & (w[items] == sw) & (h[items] == sh)
        add(0, limit, hidden)
    offset = len(ITEMS)
    for ix in pools[1:]:
        lp.addRow(1, 1, len(ix), idx[offset:offset + len(ix)], np.ones(len(ix)))
        offset += len(ix)
    measures = {key: (lo, hi) for key, lo, hi in constraints}
    for key, lo, hi in constraints:
        scope, kind = key.split('/')
        mask = (
            all_items if scope == '全部' else
            np.isin(q[items], ('S', 'Z')) if scope == '金红' else
            q[items] == scope if scope in tuple(GRADES) else
            cat[items] == scope if scope in CATEGORIES else
            area == int(scope[:-1]) if scope.endswith('格') and scope[:-1].isdigit() else
            None
        )
        if mask is None:
            continue
        if kind == '隐藏件数':
            add(lo, hi, mask & (np.arange(n) < len(ITEMS)))
        elif kind == '件数':
            add(lo, hi, mask)
        elif kind in ('占格', '轮廓占格'):
            add(lo, hi, mask, area)
        elif kind == '总价':
            add(lo / 50, hi / 50, mask, p)
        elif kind in ('单件均价', '每格均价'):
            denominator = ones if kind == '单件均价' else area
            if hi == 0:
                add(0, 0, mask)
                continue
            if not np.any(mask):
                return None
            add(1, inf, mask)
            pad = 0.005 if lo == hi else 0.0
            add(0, inf, mask, p - (lo - pad) / 50 * denominator)
            add(-inf, 0, mask, p - (hi + pad) / 50 * denominator)
            unit = '件数' if kind == '单件均价' else '占格'
            lower, upper = measures.get(scope + '/' + unit, (1, inf))
            upper = min(upper, measures.get('全部/' + unit, (0, inf))[1])
            if rows:
                max_units = 12 * rows if unit == '占格' else (12 * rows) // area[mask].min()
                upper = min(upper, max_units)
            if np.isfinite(upper) and upper <= 1000:
                sizes = np.arange(max(1, math.ceil(lower)), math.floor(upper) + 1)
                if lo == hi:
                    min_ticks, max_ticks = rounded_price_ticks(lo, sizes)
                else:
                    min_ticks = np.ceil(lo * sizes / 50 - 1e-8)
                    max_ticks = np.floor(hi * sizes / 50 + 1e-8)
                fits = min_ticks <= max_ticks
                if not np.any(fits):
                    return None
                add(sizes[fits].min(), sizes[fits].max(), mask, denominator)
                add(min_ticks[fits].min(), max_ticks[fits].max(), mask, p)
        elif kind == '最高品质':
            if 0 <= lo <= hi < 5:
                ranks = np.array([GRADES.index(g) for g in q[items]])
                add(0, 0, mask & (ranks > hi))
                add(1, inf, mask & (ranks >= lo))
        elif key in PEAK_MEASURES:
            field = area if kind == '最高品质单件占格' else p * 50
            add(1, inf, mask & (q[items] == GRADES[peak]) & (field >= lo) & (field <= hi))
        elif kind == '占格最多单价':
            add(1, inf, mask & (p >= lo / 50) & (p <= hi / 50))
    if check_only:
        lp.run()
        return lp.getModelStatus() != highspy.HighsModelStatus.kInfeasible
    if isinstance(metric, PriorTarget):
        return catalog_projection(lp, pools, items, p, area, q, metric, constraints, free_caps)
    result = []
    for maximum in (False, True):
        if maximum:
            lp.setMaximize()
        lp.run()
        status = lp.getModelStatus()
        if status == highspy.HighsModelStatus.kUnbounded and maximum:
            return (result[0], None)
        if status != highspy.HighsModelStatus.kOptimal:
            return None
        val = lp.getObjectiveValue()
        unit = 1 if metric == 'area' or count_metric else 50
        result.append(int((np.floor(val + 1e-5) if maximum else np.ceil(val - 1e-5)) * unit))
    return tuple(result) if result[0] <= result[1] else None


@lru_cache(maxsize=384)
def possible_at(tiles, facts, rows, caps, slot, category):
    forced = list(tiles)
    tile = forced[slot]
    forced[slot] = (*tile[:3], category, *tile[4:])
    return bounds(tuple(sorted(forced)), facts, rows, caps, check_only=True)


def with_outlines(facts, space):
    if space and sum(space.right_edges) > space.used:
        return (*facts, ('全部/轮廓占格', sum(space.right_edges), 12 * len(space.right_edges)))
    return facts


def apply_position_facts(state, marks, category_rows, direct):
    groups = {f['scope'] for f in direct if f['scope'] in CATEGORIES}
    if not groups or not category_rows:
        return False
    tiles, facts, _, rows, _, space, _, _ = state
    facts = with_outlines(facts, space)
    caps = space.free_caps if space else ()
    if bounds(tiles, facts, rows, caps) is None:
        return False
    if space:
        slots = {(x, y): i for i, (x, y, _, _) in enumerate(space.anchors)}
    else:
        indices = {tile: i for i, tile in enumerate(tiles)}
        slots = {(m.get('x'), m.get('y')): indices.get(tile_key(m)) for m in player_board_marks(marks, rows)}
    info = {row[0]: i for i, row in enumerate(category_rows)}
    changed = False
    for i, m in enumerate(marks):
        if m.get('cat') or m.get('owner', '1P') not in ('1P', '公共'):
            continue
        x, y = m.get('x'), m.get('y')
        slot = slots.get((x, y))
        row_index = info.get(f'{x}列{y}行')
        if slot is None or row_index is None:
            continue
        row = category_rows[row_index]
        options = row[3].split('、')
        tile = tiles[slot]
        rejected = {c for c in groups.intersection(options) if not possible_at(tiles, facts, rows, caps, slot, c)}
        remain = [c for c in options if c not in rejected]
        if not remain or not rejected:
            continue
        m = dict(m, excluded_cats=tuple(sorted(set(tile[4]) | rejected)))
        if len(remain) == 1:
            m['cat'] = remain[0]
        marks[i] = m
        category_rows[row_index] = (*row[:3], '、'.join(remain), '数值排除后唯一' if len(remain) == 1 else '品类数值排除')
        changed = True
    return changed


@lru_cache(maxsize=80)
def forecast_bounds(tiles, facts, rows, caps):
    for lower in (True, False):
        ordinary = bounds(tiles, facts, rows, caps, lower, 'below')
        complete = bounds(tiles, facts, rows, caps, lower, 'single')
        valid = [b for b in (ordinary, complete) if b is not None]
        if valid:
            hi = None if any(b[1] is None for b in valid) else max(b[1] for b in valid)
            return ((min(b[0] for b in valid), hi), lower, True)
        only = bounds(tiles, facts, rows, caps, lower)
        if only is not None:
            return (only, lower, False)
    return (None, False, False)


@lru_cache(maxsize=3)
def catalog_shortfall(entry):
    model = bank(entry)
    return sum(
        model[g + '/件数'].astype('int64') * GRADE_MAX[g] - model[g + '/总价'].astype('int64')
        for g in GRADES
    )


@lru_cache(maxsize=4096)
def visible_estimate(tile, entry):
    return weighted_item_value(tile_indices(tile), bank(entry)['item_weight'])


def apply_unit_prices(ranges):
    for key, (avg_low, avg_high) in tuple(ranges.items()):
        if not key.endswith('/单件均价') or avg_low != avg_high or avg_low <= 0:
            continue
        scope = key.split('/')[0]
        count_key, total_key = scope + '/件数', scope + '/总价'
        total_low, total_high = ranges.get(total_key, (0, math.inf))
        count_low, count_high = ranges.get(count_key, (1, math.inf))
        count_low = max(1, count_low, total_low / (avg_low + 0.005))
        if avg_low > 0.005:
            count_high = min(count_high, total_high / (avg_low - 0.005))
        if not math.isfinite(count_high) or count_high > 1000:
            continue
        feasible = []
        for n in range(math.ceil(count_low - 1e-8), math.floor(count_high + 1e-8) + 1):
            least, most = rounded_price_ticks(avg_low, n)
            lo = max(total_low, 50 * least)
            hi = min(total_high, 50 * most)
            if lo <= hi:
                feasible.append((n, lo, hi))
        if not feasible:
            continue
        ranges[count_key] = (feasible[0][0], feasible[-1][0])
        if len(feasible) == 1 or total_key in ranges:
            ranges[total_key] = (feasible[0][1], feasible[-1][2])


def counted_averages(facts):
    ranges = {}
    for key, lo, hi in facts:
        old = ranges.get(key, (lo, hi))
        ranges[key] = (max(old[0], lo), min(old[1], hi))
    if any(lo > hi for lo, hi in ranges.values()):
        return facts
    families = [
        ('全部', tuple(GRADES)),
        ('全部', CATEGORIES),
        ('全部', ('C', 'B', 'A', '金红')),
        ('金红', ('S', 'Z')),
    ]
    while True:
        apply_unit_prices(ranges)
        changed = False
        for total_scope, parts in families:
            for kind in ('件数', '占格'):
                total_key = f'{total_scope}/{kind}'
                keys = [f'{g}/{kind}' for g in parts]
                known = [key for key in keys if key in ranges and ranges[key][0] == ranges[key][1]]
                total = ranges.get(total_key)
                if len(known) == len(keys):
                    key = total_key
                    n = sum(ranges[k][0] for k in known)
                elif total and total[0] == total[1] and len(known) == len(keys) - 1:
                    key = next(k for k in keys if k not in known)
                    n = total[0] - sum(ranges[k][0] for k in known)
                else:
                    continue
                old = ranges.get(key, (0, math.inf))
                if not (old[0] <= n <= old[1]) or old == (n, n):
                    continue
                ranges[key] = (n, n)
                changed = True
        if not changed:
            break
    return tuple(sorted((key, *limits) for key, limits in ranges.items()))


def with_peak_counts(stats):
    stats = list(stats)
    caps = [float(s.get('upper', s['value'])) for s in stats if s['scope'] == '全部' and s['kind'] == '最高品质']
    if not caps or not (0 <= min(caps) < len(GRADES)):
        return stats
    absent = {s['scope'] for s in stats if s['kind'] == '件数' and float(s.get('upper', s['value'])) == 0}
    stats.extend(dict(scope=g, kind='件数', value='0') for g in GRADES[int(min(caps)) + 1:] if g not in absent)
    return stats


class WarehouseState(NamedTuple):
    tiles: tuple
    facts: tuple
    floors: tuple
    rows: int | None
    reference: tuple | None
    space: Layout | None
    turn: int
    entry: int


def player_board_marks(marks, rows):
    return constrain_outlines(
        [resolve_outline_grade(m) for m in marks if m.get('owner', '1P') in ('1P', '公共')],
        rows,
    )


def state_for(
    stats,
    marks,
    rows,
    reference=None,
    entry=0,
    dark_tail=0,
    turn=0,
    role='',
    dark_cells=(),
    draws=0,
    covered_count=None,
    bottom_history=(),
):
    own = lambda r: r.get('owner', '1P') in ('1P', '公共')
    stats = [s for s in stats if own(s)]
    marks = player_board_marks(marks, rows)
    facts, floors = known_state(with_peak_counts(stats), marks)
    facts = counted_averages(facts)
    tiles = tuple(sorted(tile_key(m) for m in marks))
    space = layout(marks, rows)
    if space:
        positions = sorted((tile_key(m), m['x'], m['y']) for m in marks)
        space = space._replace(
            anchors=tuple((x, y, t[0], t[1]) for t, x, y in positions),
            bottom_history=bottom_history,
        )
    if space and (draws or covered_count is not None):
        space = space._replace(
            draws=draws,
            covered_count=covered_count if covered_count == len(tiles) else None,
        )
    if space and 0 < dark_tail < rows and space.right_edges[-dark_tail - 1] and not any(space.right_edges[-dark_tail:]):
        turn = max(0, min(4, turn or 0))
        space = space._replace(
            dark_tail=dark_tail,
            turn=turn,
            free_grades=tuple(GRADES[:min(3, turn)]) if role == '雅' else (),
            closed_suffix=closed_last_rows(marks, space.right_edges, dark_cells) if dark_tail == 1 else -1,
        )
    keys = {key for key, _, _ in facts}
    tightened = []
    for key, lo, hi in facts:
        scope, kind = key.split('/')
        if kind != '件数' or scope not in CATEGORIES or lo >= hi:
            continue
        if scope + '/单件均价' not in keys and (scope + '/隐藏件数', 0, 0) not in facts:
            continue
        feasible = bounds(
            tiles,
            with_outlines(facts, space),
            rows,
            space.free_caps if space else (),
            metric=('件数', scope),
        )
        if feasible and feasible != (lo, hi):
            tightened.append((key, *feasible))
    size_means = [
        (key.split('/')[0], key.endswith('/每格均价'), lo)
        for key, lo, hi in facts
        if key.split('/')[0][:-1].isdigit()
        and key.split('/')[0].endswith('格')
        and key.split('/')[1] in ('单件均价', '每格均价')
        and lo == hi
        and lo > 0
    ]
    if rows and size_means:
        physical = with_outlines(facts, space)
        if space and space.covered_count is not None:
            physical = (*physical, ('全部/件数', space.covered_count, space.covered_count))
        for scope, per_cell, mean in size_means:
            count = bounds(
                tiles,
                physical,
                rows,
                space.free_caps if space else (),
                metric=('件数', scope),
            )
            if not count or count[1] is None:
                continue
            size = int(scope[:-1])
            choices = []
            for n in range(max(1, count[0]), count[1] + 1):
                low, high = rounded_price_ticks(mean, n * size if per_cell else n)
                if low <= high:
                    choices.append((n, low, high))
            if not choices:
                continue
            first, last = choices[0], choices[-1]
            tightened.extend((
                (scope + '/件数', first[0], last[0]),
                (scope + '/占格', size * first[0], size * last[0]),
                (scope + '/总价', 50 * first[1], 50 * last[2]),
            ))
    if tightened:
        facts = counted_averages((*facts, *tightened))
    return WarehouseState(
        tiles,
        facts,
        floors,
        rows,
        tuple(reference) if reference else None,
        space,
        turn or 0,
        entry,
    )


@lru_cache(maxsize=192)
def packing_footprint(state):
    full = (12,) * (state.rows or 0)
    space = state.space
    if not space:
        return ((0,) * len(full), full)
    if space.candidate_footprint:
        return space.candidate_footprint
    seen = space.right_edges
    bottom = next((row for row in range(len(seen), 0, -1) if seen[row - 1]), 0)
    if not bottom:
        return (seen, full)
    candidate = (12,) * (bottom - 1) + seen[bottom - 1:]
    dark = space.dark_tail
    if candidate == seen and not dark:
        return (seen, full)
    area = covered_area(state) or bounds(
        state.tiles,
        with_outlines(state.facts, space),
        state.rows,
        space.free_caps,
        metric='area',
    )
    if not area:
        return (seen, full)
    pairs = grid_totals(state)
    admissible = {n for n, _ in pairs} if pairs is not None else range(area[0], area[1] + 1)

    def fits(low, high):
        return any(low <= n <= high for n in admissible)

    floors = candidate if fits(sum(candidate), sum(full)) else seen
    caps = full
    for n in range(dark, 0, -1):
        if fits(sum(floors), 12 * (len(full) - n)):
            caps = full[:-n] + (0,) * n
            return (floors, caps)
    return (floors, caps)


def weighted_quantiles(v, w, quantiles):
    order = np.argsort(v)
    return np.interp(quantiles, np.cumsum(w[order]) - w[order] * 0.5, v[order])


@lru_cache(maxsize=48)
def peak_evidence(state):
    tiles, facts, _, rows, _, space, _, entry = state
    clues = [(k, a, b) for k, a, b in facts if k in PEAK_MEASURES]
    if not clues:
        return ((), None)
    physical = with_outlines(facts, space)
    feasible = tuple(
        g
        for g in possible_peak_ranks(tiles, facts)
        if bounds(
            tiles,
            (*physical, ('全部/最高品质', g, g)),
            rows,
            space.free_caps if space else (),
            check_only=True,
        )
    )
    model = bank(sample_key(state))
    slots = model['peak_items'].astype(int)
    present = slots > 0
    likelihood = np.isin(model['全部/最高品质'], feasible).astype(float)
    for k, a, b in clues:
        field = np.array([0] + [i['w'] * i['h'] if k.endswith('占格') else i['price'] for i in ITEMS])[slots]
        likelihood *= ((field >= a) & (field <= b) & present).sum(1) / present.sum(1)
    return (feasible, likelihood)


def tail_item_pool(state, model, ix):
    tiles, facts, _, _, _, space, _, entry = state
    count = np.maximum(1, model['全部/件数'][ix])
    visible = {g: sum(t[2] == g for t in tiles) for g in GRADES}
    eligible = [g for g in GRADES if g not in space.free_grades]
    caps = {k.split('/')[0]: hi for k, _, hi in facts if k.endswith('/件数')}
    if entry in ROOMS:
        for g, (_, hi) in zip('SZ', room_count_limits(state)):
            caps[g] = min(hi, caps.get(g, hi))
    eligible = [g for g in eligible if caps.get(g, math.inf) > visible[g]]
    left = sum(
        (np.maximum(0, np.minimum(model[g + '/件数'][ix], caps.get(g, math.inf)) - visible[g]) for g in eligible),
        start=np.zeros(len(ix)),
    )
    unseen = np.minimum(np.maximum(count - len(tiles), 0), left)
    public_miss = (1 - 1 / count) ** (2 * max(0, space.turn - 1))
    prior = public_miss * np.maximum(0, 1 - space.draws / count)
    miss = np.minimum(0.99, (unseen + 0.5) / (count + 1)) * prior
    shapes = tuple(sorted({(a['w'], a['h']) for a in ITEMS if a['q'] in eligible and a['h'] <= 2}))
    return (left, miss, shapes)


def dark_tail_evidence(state, model, ix):
    _, _, _, rows, _, space, _, _ = state
    profiles = model['occupied_rows'][ix, :rows]
    cells = profiles.sum(axis=1).astype(int)
    count = np.maximum(1, model['全部/件数'][ix])
    left, miss, shapes = tail_item_pool(state, model, ix)
    tail_area = profiles[:, -space.dark_tail:].sum(axis=1)
    pieces = tail_area * count / np.maximum(1, cells)
    blank = tail_area == 0
    if space.closed_suffix >= 0:
        extra = np.clip(cells - sum(space.right_edges), 0, 12 + space.closed_suffix)
        upper = np.clip(extra - profiles[:, -1], np.maximum(0, extra - 12), np.minimum(extra, space.closed_suffix))
        lower = extra - upper
        blank = lower == 0
        pairs, inverse = np.unique(np.column_stack((upper, lower)), axis=0, return_inverse=True)
        pieces = np.array([pocket_items(int(a), int(b), 12 - space.closed_suffix, shapes) for a, b in pairs])[inverse]
    with np.errstate(divide='ignore'):
        logp = pieces * np.log(np.maximum(miss, 1e-12))
    if space.closed_suffix >= 0:
        logp = np.where(pieces <= left, logp, -np.inf)
    return (logp, blank)


@lru_cache(maxsize=128)
def exact_subtotals(facts):
    groups = {}
    for key, low, high in facts:
        if low != high:
            continue
        scope, kind = key.split('/')
        groups.setdefault(scope, {})[kind] = low
    totals = {}
    for scope, group in groups.items():
        if '总价' in group:
            totals[scope] = group['总价']
            continue
        for average, count in (('单件均价', '件数'), ('每格均价', '占格')):
            if average not in group or count not in group:
                continue
            lo, hi = rounded_price_ticks(group[average], int(group[count]))
            if lo == hi:
                totals[scope] = lo * 50
    return totals


@lru_cache(maxsize=48)
def category_draws(tiles, facts, entry):
    known = {key: (lo, hi) for key, lo, hi in facts}
    totals = exact_subtotals(facts)
    if not any(s + '/' + k in known for s in CATEGORIES for k in ('件数', '隐藏件数', '总价', '每格均价')):
        return ((), None)
    ceiling = known.get('全部/最高品质', (0, len(GRADES) - 1))[1]
    eligible = np.array([GRADES.index(a['q']) <= ceiling for a in ITEMS])
    pools = [tuple(i for i in tile_indices(t) if eligible[i]) for t in tiles]
    possible = [{ITEMS[i]['cat'] for i in pool} for pool in pools]
    closed = []
    for cat in CATEGORIES:
        count = known.get(cat + '/件数')
        counted = count and count[0] == count[1] and count[0] == int(count[0]) and 0 <= count[0] <= 144
        if cat in totals or counted or known.get(cat + '/隐藏件数') == (0, 0):
            closed.append(cat)
    if not closed:
        return ((), None)
    model = bank(entry)
    size = len(model['truth'])
    rng = np.random.default_rng(257129)
    cats = np.asarray([a['cat'] for a in ITEMS])
    prices = np.asarray([a['price'] for a in ITEMS])
    areas = np.asarray([a['w'] * a['h'] for a in ITEMS])
    relevant = set(closed)
    saturated = {
        cat
        for cat in closed
        if known.get(cat + '/件数', (0, math.inf))[1] == sum(p == {cat} for p in possible)
    }
    counts = {s: np.zeros(size, int) for s in closed}
    cells = {s: np.zeros(size, int) for s in closed}
    values = {s: np.zeros(size, float) for s in closed}
    for pool, options in zip(pools, possible):
        if len(options) > 1 and (options & saturated):
            pool = tuple(i for i in pool if ITEMS[i]['cat'] not in saturated)
            options = options - saturated
        scopes = relevant & options
        if not scopes:
            continue
        idx = np.asarray(pool)
        weights = model['item_weight'][idx]
        chosen = rng.choice(idx, size, p=weights / weights.sum())
        for cat in scopes:
            selected = cats[chosen] == cat
            counts[cat] += selected
            cells[cat] += selected * areas[chosen]
            values[cat] += selected * prices[chosen]
    valid = np.ones(size, bool)
    for cat in closed:
        count = known.get(cat + '/件数')
        if cat not in totals and count and count[0] == count[1] and known.get(cat + '/隐藏件数') != (0, 0):
            missing = count[0] - counts[cat]
            valid &= missing >= 0
            pool = np.flatnonzero((cats == cat) & eligible)
            if not len(pool) and np.any(missing > 0):
                return (tuple(closed), None)
            weights = model['item_weight'][pool]
            for slot in range(max(0, int(missing.max()))):
                active = missing > slot
                selected = rng.choice(pool, active.sum(), p=weights / weights.sum())
                cells[cat][active] += areas[selected]
                values[cat][active] += prices[selected]
            counts[cat] = counts[cat] + np.maximum(missing, 0)
        if cat in totals:
            values[cat].fill(totals[cat])
            if known.get(cat + '/隐藏件数') != (0, 0):
                continue
        for kind, amount in (('件数', counts[cat]), ('占格', cells[cat])):
            if cat + '/' + kind in known:
                lo, hi = known[cat + '/' + kind]
                valid &= (amount >= lo) & (amount <= hi)
        if cat in totals:
            continue
        amount = values[cat]
        for kind, units in (('单件均价', counts[cat]), ('每格均价', cells[cat])):
            limits = known.get(cat + '/' + kind)
            if not limits or limits[0] != limits[1]:
                continue
            lo = np.ceil((limits[0] - 0.005) * units / 50 - 1e-8)
            hi = np.floor((limits[0] + 0.005) * units / 50 + 1e-8)
            valid &= (lo == hi) & ((units > 0) | (limits[0] == 0))
            amount = lo * 50
        if cat + '/总价' in known:
            lo, hi = known[cat + '/总价']
            valid &= (amount >= lo) & (amount <= hi)
        values[cat] = amount
    if not valid.any():
        return (tuple(closed), None)
    if not valid.all():
        selected = rng.choice(np.flatnonzero(valid), size, replace=True)
        values = {cat: amount[selected] for cat, amount in values.items()}
    return (tuple(closed), values)


@lru_cache(maxsize=48)
def category_inventory(tiles, facts, entry):
    closed, draws = category_draws(tiles, facts, entry)
    return (closed, sum(draws.values()) if draws else None)


def sample_facts(facts):
    ranges = {key: (lo, hi) for key, lo, hi in facts}
    for key, lo, hi in facts:
        if key in ('金红/件数', '金红/占格'):
            gold = ranges.get('S' + key[2:])
            red = ranges.get('Z' + key[2:])
            if gold and red and lo <= gold[0] + red[0] and gold[1] + red[1] <= hi:
                continue
        yield (key, lo, hi)


@lru_cache(maxsize=24)
def situation(state, independent_tail=False):
    tiles, facts, floors, rows, reference, space, _, entry = state
    key_for_bank = sample_key(state)
    model = bank(key_for_bank)
    y = model['truth'].astype(float)
    ordinary = model['全部/件数'] > model['S/件数'].astype(int) + model['Z/件数']
    _, keep_ordinary, below = (
        forecast_bounds(tiles, with_outlines(facts, space), rows, space.free_caps if space else ())
        if tiles or facts
        else (None, True, True)
    )
    support = ordinary if keep_ordinary else ~ordinary
    if below:
        fixed = [p for t in tiles if (p := tile_prices(t)) and len({price for _, price in p}) == 1]
        known_shortfall = sum(min(GRADE_MAX[g] - price for g, price in choices) for choices in fixed)
        permitted = (catalog_shortfall(key_for_bank) > known_shortfall) | (model['全部/件数'] <= len(fixed) + 1)
        if np.any(support & permitted):
            support = support & permitted
    if not support.any():
        support = ordinary
    seen_red = dict(floors).get('Z/件数', 0)
    if seen_red and (support & (model['Z/件数'] >= seen_red)).any():
        support = support & (model['Z/件数'] >= seen_red)
    for key, lo, hi in facts:
        if key != '全部/最高品质':
            continue
        ranks = model[key]
        matching = (ranks >= lo) & (ranks <= hi)
        if (support & matching).any():
            support &= matching
    if key_for_bank != entry:
        count_mask = np.ones(len(y), bool)
        for grade, (lo, hi) in zip('SZ', room_count_limits(state)):
            counts = model[grade + '/件数']
            count_mask &= (counts >= lo) & (counts <= hi)
        if np.any(support & count_mask):
            support = support & count_mask
    distance = np.zeros(len(y))
    allowed = np.ones(len(y), bool)
    structural = np.ones(len(y), bool)
    columns = []
    observed = []
    totals = exact_subtotals(tuple(f for f in facts if f[0] in model and f[0] not in PEAK_MEASURES))
    closed, inventory = category_inventory(tiles, facts, key_for_bank)
    unsupported = False
    _, peak_weight = peak_evidence(state)
    if peak_weight is not None and (peak_weight > 0).sum() >= 8 and (support & (peak_weight > 0)).sum() >= 8:
        support &= peak_weight > 0
    for key, lo, hi in sample_facts(facts):
        if key in PEAK_MEASURES or key not in model:
            continue
        scope, kind = key.split('/')
        if scope in closed and '价' in kind:
            continue
        col = model[key].astype(float)
        err = np.maximum(np.maximum(lo - col, col - hi), 0)
        delta = err / max(col.std(), 1)
        distance += delta ** 2
        integral = key.endswith(('/件数', '/占格', '/最高品质'))
        if integral:
            allowed &= err == 0
        if hi == 0 or key.endswith('/最高品质'):
            structural &= err == 0
        if delta.min() > 0.3 or (integral and err.min() > 0):
            unsupported = True
        if lo == hi:
            columns.append(col)
            observed.append(lo)
    for key, floor in floors:
        if key not in model:
            continue
        col = model[key]
        delta = np.maximum(floor - col, 0) / max(col.std(), 1)
        distance += delta ** 2
        if key.endswith('/件数'):
            allowed &= col >= floor
        if floor > col.max():
            unsupported = True
    open_categories = [c for c in CATEGORIES if c not in closed]
    if len(open_categories) == 1 and tiles:
        cat = open_categories[0]
        pools = [{(ITEMS[i]['cat'], ITEMS[i]['q']) for i in tile_indices(t)} for t in tiles]
        known = {key: (lo, hi) for key, lo, hi in facts}
        observed_counts = {c: sum(bool(pool) and all(s == c for s, _ in pool) for pool in pools) for c in closed}
        complete = all(
            known.get(c + '/隐藏件数') == (0, 0) or known.get(c + '/件数') == (n, n)
            for c, n in observed_counts.items()
        )
        for rank, grade in enumerate(GRADES):
            pair = (cat, grade)
            lower = sum(pool == {pair} for pool in pools)
            upper = math.inf
            count = known.get(grade + '/件数')
            if complete and count:
                outside = {(c, grade) for c in closed}
                lower = max(lower, count[0] - sum(bool(pool & outside) for pool in pools))
                upper = count[1] - sum(bool(pool) and pool <= outside for pool in pools)
            if lower > upper or (not lower and not np.isfinite(upper)):
                continue
            col = model[cat + '/已知品质'][:, rank].astype(float)
            error = np.maximum(np.maximum(lower - col, col - upper), 0)
            distance += (error / max(col.std(), 1)) ** 2
            allowed &= error == 0
            if lower == upper:
                columns.append(col)
                observed.append(lower)
            else:
                columns.append(col - np.clip(col, lower, upper))
                observed.append(0.0)
    if rows:
        allowed &= model['rows'] == rows
        distance += ((model['rows'] - rows) / 2.0) ** 2
        empties = 12 * model['rows'].astype(int) - model['全部/占格']
        distance += (np.maximum(empties - DEFAULT_EMPTY_CELLS, 0) / 12.0) ** 2
    if space and tiles:
        coverage = covered_area(state)
        if coverage is not None:
            for key, (lo, hi) in (('全部/件数', (space.covered_count, space.covered_count)), ('全部/占格', coverage)):
                if any(k == key and a == b for k, a, b in facts):
                    continue
                col = model[key].astype(float)
                distance += (np.maximum(np.maximum(lo - col, col - hi), 0) / max(1, col.std())) ** 2
                if lo == hi:
                    columns.append(col)
                    observed.append(lo)
        actual = (np.asarray(space.features)[:len(model['space_center'])] - model['space_center']) / model['space_scale']
        if 'occupied_rows' in model:
            profiles = model['occupied_rows'][:, :rows]
            deficit = np.maximum(np.asarray(space.right_edges) - profiles, 0)
            allowed &= ~deficit.any(axis=1)
            distance += np.square(deficit / 3.0).sum(axis=1) / max(1, np.count_nonzero(space.right_edges))
            contour = np.maximum(np.asarray(space.outer_edges) - profiles, 0)
            distance += np.square(contour / 5.0).sum(axis=1) / max(1, np.count_nonzero(space.outer_edges))
        masks = (model['masked'] - model['space_center']) / model['space_scale']
        distance += np.minimum((masks - actual) ** 2, 25).mean(1)
        remaining = masks @ model['space_coef'][:, 0]
        visible = sum(visible_estimate(t, key_for_bank) for t in tiles)
        if closed:
            for column in (1, 2):
                columns.append(masks @ model['space_coef'][:, column])
                observed.append(float(actual @ model['space_coef'][:, column]))
        else:
            columns.append(remaining + model['visible_value'] / 10000 if totals else remaining)
            observed.append(float(actual @ model['space_coef'][:, 0]) + (visible / 10000 if totals else 0))
    allowed &= support
    structural &= support
    if structural.sum() < 48:
        unsupported = True
    candidates = allowed if allowed.sum() >= 96 else structural if structural.sum() >= 48 else support
    if space and space.closed_suffix >= 0 and not independent_tail:
        compatible = structural & (model['rows'] == rows) & (model['全部/占格'] >= sum(space.right_edges))
        if (candidates & compatible).sum() >= 16:
            candidates = candidates & compatible
    ix = np.flatnonzero(candidates)
    d = distance[ix]
    near = np.partition(d, min(95, len(d) - 1))[min(95, len(d) - 1)]
    unsupported |= near > 2.25
    w = np.exp(-np.minimum(60, (d - d.min()) / max(0.03, near - d.min())))
    w *= model['case_weight'][ix]
    if space and space.dark_tail and 'occupied_rows' in model and not independent_tail:
        log_likelihood, _ = dark_tail_evidence(state, model, ix)
        if np.isfinite(log_likelihood).any():
            w *= np.exp(log_likelihood - log_likelihood.max())
    if peak_weight is not None and np.count_nonzero(w * peak_weight[ix] > 0.0001) >= 8:
        w *= peak_weight[ix]
    if reference:
        low, high = reference
        reference_values = y[ix]
        if closed and inventory is not None:
            reference_values = sum(
                (model[c + '/总价'][ix] for c in CATEGORIES if c not in closed),
                start=np.full(len(ix), inventory.mean()),
            )
        error = np.maximum(np.maximum(low - reference_values, reference_values - high), 0)
        scale = max(50.0, high - low, high * 0.2)
        w *= 0.2 + 0.8 * np.exp(-np.minimum(error / scale, 40))
    threshold = 0.0001 * w.max() if space and space.dark_tail else 0.0001
    keep = w > threshold
    ix = ix[keep]
    w = w[keep]
    w /= w.sum()
    families = [['全部'], list(GRADES), list(CATEGORIES), [s for s in totals if s.endswith('格')]]
    scopes = max(([s for s in family if s in totals] for family in families), key=lambda ss: sum(totals[s] for s in ss))
    if closed:
        adjusted = sum(
            (model[c + '/总价'][ix] for c in CATEGORIES if c not in closed),
            start=np.zeros(len(ix)),
        )
        if inventory is not None:
            adjusted += inventory.mean()
    else:
        adjusted = y[ix].copy()
        if space and tiles and not totals:
            adjusted += visible - model['visible_value'][ix]
        for s in scopes:
            adjusted += totals[s] - model[s + '/总价'][ix]
    x = np.column_stack([np.ones(len(y)), *columns])[ix]
    obs = np.array([1.0, *observed])
    return (ix, w, adjusted, x, obs, bool(unsupported))


@lru_cache(maxsize=48)
def room_red_counts(state):
    tiles, facts, floors, rows, _, space, _, entry = state
    if entry not in ROOMS:
        return ()
    low, high = room_count_limits(state)[1]
    if rows:
        high = min(high, 12 * rows - len([t for t in tiles if t[2] and t[2] != 'Z']))
    if not tiles and not facts:
        return tuple(range(low, high + 1))
    physical = with_outlines(facts, space)
    return tuple(
        n
        for n in range(low, high + 1)
        if bounds(
            tiles,
            (*physical, ('Z/件数', n, n)),
            rows,
            space.free_caps if space else (),
            check_only=True,
        )
    )


def warehouse_quantiles(state, values, weights, indices):
    band = weighted_quantiles(values, weights, [0.1, 0.5, 0.9])
    if indices is not None and state[-1] == 100000 and 0 in room_red_counts(state):
        zero = bank(sample_key(state))['Z/件数'][indices] == 0
        mass = weights[zero]
        if mass.size and mass.sum() ** 2 >= 16 * (mass @ mass):
            band[0] = min(band[0], weighted_quantiles(values[zero], mass / mass.sum(), [0.25])[0])
    return band


@lru_cache(maxsize=2048)
def fixed_tile_value(tile):
    indices = tile_indices(tile)
    prices = {ITEMS[i]['price'] for i in indices}
    if len(prices) != 1:
        return (0, frozenset())
    scopes = set()
    for i in indices:
        a = ITEMS[i]
        scopes.update((a['q'], a['cat'], f"{a['w'] * a['h']}格"))
        if a['q'] in ('S', 'Z'):
            scopes.add('金红')
    return (prices.pop(), frozenset(scopes))


def confirmed_value(tiles, facts):
    fixed = [fixed_tile_value(t) for t in tiles]
    totals = exact_subtotals(facts)
    if '全部' in totals:
        return totals['全部']
    best = sum(price for price, _ in fixed)
    for family in (GRADES, ('C', 'B', 'A', '金红'), CATEGORIES, [s for s in totals if s.endswith('格')]):
        scopes = totals.keys() & set(family)
        if not scopes:
            continue
        subtotal = sum(totals[s] for s in scopes)
        outside = sum(price for price, possible in fixed if scopes.isdisjoint(possible))
        best = max(best, subtotal + outside)
    return best


def final_value_weights(values, weights, confirmed):
    weights = weights / weights.sum()
    mean = float(weights @ values)
    unresolved = max(0.0, mean - confirmed)
    reduction = unresolved * (1 / 6) * min(1.0, unresolved / 9000000)
    if reduction < 1:
        return weights
    target = max(mean - reduction, weighted_quantiles(values, weights, [0.1])[0])
    if target >= mean - 1:
        return weights
    costs = (values - values.min()) / max(mean - values.min(), 1.0)
    max_concentration = max(0.0625, weights @ weights)
    low, high = 0.0, 64.0
    result = weights
    for _ in range(22):
        strength = (low + high) / 2
        trial = weights * np.exp(-np.minimum(700.0, strength * costs))
        trial /= trial.sum()
        if trial @ values < target or trial @ trial > max_concentration:
            high = strength
        else:
            low = strength
            result = trial
    return result


@lru_cache(maxsize=32)
def located_price_samples(state):
    tiles, facts, _, rows, reference, space, _, entry = state
    if not tiles or not space or (space.covered_count != len(tiles) and ('全部/件数', len(tiles), len(tiles)) not in facts):
        return None
    price_measures = {'最高品质', '隐藏件数', '占格', '每格均价', '总价', '单件均价', '件数'}
    if any(k.split('/')[1] not in price_measures for k, _, _ in facts):
        return None
    pools, _ = residual_pools(tuple(tile_indices(t) for t in tiles), facts)
    if any(not p for p in pools):
        return None
    if state.turn >= 2 and all(t[0] and t[1] for t in tiles) and sum(space.right_edges) != space.used:
        return None
    weights = catalog_weights(sample_key(state))
    rng = np.random.default_rng(78123)
    count = 4096
    last_row = None
    if any(not t[0] and any(ITEMS[i]['w'] * ITEMS[i]['h'] != 1 for i in p) for t, p in zip(tiles, pools)):
        if not space.anchors:
            return None
        by_shape = []
        for pool in pools:
            groups = {}
            for i in pool:
                groups.setdefault((ITEMS[i]['w'], ITEMS[i]['h']), []).append(i)
            by_shape.append(groups)
        domain = packing_footprint(state)
        layouts = covered_layouts(
            space.anchors,
            tuple(tuple(sorted(g)) for g in by_shape),
            rows,
            *domain,
            space.bottom_history,
            tuple(bool(t[2]) for t in tiles),
        )
        area_range = covered_area(state)
        if area_range is None and ('全部/件数', len(tiles), len(tiles)) in facts:
            area_range = bounds(tiles, with_outlines(facts, space), rows, space.free_caps, metric='area')
        if area_range:
            layouts = [layout for layout in layouts if area_range[0] <= sum(w * h for w, h in layout[0][0]) <= area_range[1]]
        if not layouts:
            return None
        log_mass = [
            {(w, h): math.log(weights[group].sum() / (1 if t[0] or t[2] else w * h)) for (w, h), group in groups.items()}
            for groups, t in zip(by_shape, tiles)
        ]
        logs = np.array(
            [math.log(multiplicity) + sum(m[q] for m, q in zip(log_mass, shape)) for (shape, _), multiplicity in layouts]
        )
        mass = np.exp(logs - logs.max())
        count = 8192
        layout_ids = rng.choice(len(layouts), count, p=mass / mass.sum())
        last_row = np.array([last for (_, last), _ in layouts])[layout_ids]
        picks = np.empty((len(tiles), count), dtype=int)
        for i, groups in enumerate(by_shape):
            for shape, group in groups.items():
                mask = np.array([shapes[i] == shape for (shapes, _), _ in layouts])[layout_ids]
                picks[i, mask] = rng.choice(group, mask.sum(), p=weights[group] / weights[group].sum())
    else:
        picks = np.stack([rng.choice(pool, count, p=weights[list(pool)] / weights[list(pool)].sum()) for pool in pools])
        if space.anchors:
            last_row = np.full(count, max(y + (h or 1) - 1 for _, y, _, h in space.anchors))
    areas = np.array([i['w'] * i['h'] for i in ITEMS])[picks]
    prices = np.array([i['price'] for i in ITEMS])[picks]
    total = prices.sum(axis=0)
    valid = compatible_trials(picks, facts, len(tiles))
    if state.turn >= 2:
        grades = np.asarray([a['q'] for a in ITEMS])[picks]
        for grade, (low, high) in zip('SZ', room_count_limits(state)):
            n = (grades == grade).sum(axis=0)
            valid &= (n >= low) & (n <= high)
    if reference and total.max() >= reference[0]:
        valid &= total >= reference[0]
    if valid.sum() < 16:
        return None
    total = total[valid]
    weights = red_count_weight(np.asarray([i['q'] == 'Z' for i in ITEMS])[picks[:, valid]].sum(axis=0))
    weights /= weights.sum()
    if entry == RICH_ROOM_ENTRY:
        feasible = bounds(tiles, with_outlines(facts, space), state[3], space.free_caps)
        weights = final_value_weights(total, weights, max(confirmed_value(tiles, facts), feasible[0] if feasible else 0))
    return total, weights, areas[:, valid].sum(axis=0), last_row[valid] if last_row is not None else None


@lru_cache(maxsize=48)
def comparable_price_samples(state):
    located = located_price_samples(state)
    if located is not None:
        return located[0], located[1], None
    ix, w, y, x, obs, unsupported = situation(state)
    key_for_bank = sample_key(state)
    model = bank(key_for_bank)
    tail = tail_distribution(state)
    if tail is not None and state[5].closed_suffix >= 0 and not any(k == '全部/占格' and a == b for k, a, b in state[1]):
        if 1 / (w @ w) < 96:
            ix, w, y, x, obs, unsupported = situation(state, independent_tail=True)
        x = np.column_stack((x, model['全部/占格'][ix]))
        obs = np.append(obs, tail[2])
    fitted = regress(x, y, w, x)
    predicted = regress(x, y, w, obs[None, :])[0] + y - fitted
    tiles, facts, floors, rows, reference, space, _, entry = state
    closed, inventory = category_inventory(tiles, facts, key_for_bank)
    physical = with_outlines(facts, space)
    caps = space.free_caps if space else ()
    if covered_area(state) is not None:
        physical = (*physical, ('全部/件数', space.covered_count, space.covered_count))
    compatible_price = np.ones(len(ix), dtype=bool)
    if closed:
        if inventory is None:
            return None
        open_categories = tuple(cat for cat in CATEGORIES if cat not in closed)
        remaining = predicted - inventory.mean()
        limits = bounds(tiles, physical, rows, caps, metric=open_categories)
        if limits is None:
            return None
        if limits[0] == limits[1]:
            remaining = np.full_like(remaining, limits[0])
        else:
            compatible_price = remaining >= limits[0]
            if limits[1] is not None:
                compatible_price &= remaining <= limits[1]
            if w[compatible_price].sum() < 0.1 * w.sum():
                return None
        predicted = remaining + inventory[ix]
    # 尾部倾斜放在类别闭包分支之外：只要场次已知就按预测值压高尾，
    # 即使没有任何品类被线索闭合（例如仅读到「Z 级 2 件」）。
    if entry:
        w = w * tail_weight(predicted, entry) / model['case_weight'][ix]
        w = w / w.sum()
    valid = (
        compatible_price
        & np.isfinite(predicted)
        & (predicted >= 0)
        & (model['Z/件数'][ix] >= dict(floors).get('Z/件数', 0))
    )
    if key_for_bank != entry:
        for grade, (lo, hi) in zip('SZ', room_count_limits(state)):
            counts = model[grade + '/件数'][ix]
            valid &= (counts >= lo) & (counts <= hi)
    for key, lo, hi in sample_facts(facts):
        if (key.startswith('金红/') or key == 'Z/件数' or (key.endswith('格/件数') and lo == hi)) and key in model:
            counts = model[key][ix]
            valid &= (counts >= lo) & (counts <= hi)
        elif key == '全部/最高品质':
            ranks = model[key][ix]
            valid &= (ranks >= lo) & (ranks <= hi)
    feasible, likelihood = peak_evidence(state)
    if likelihood is not None:
        valid &= likelihood[ix] > 0
        ranks = model['全部/最高品质'][ix]
        for rank in feasible:
            lo, hi = bounds(tiles, (*physical, ('全部/最高品质', rank, rank)), rows, caps)
            within = predicted >= lo
            if hi is not None:
                within &= predicted <= hi
            valid &= (ranks != rank) | within
    limits = bounds(tiles, physical, rows, caps) if tiles or facts else (0, None)
    if limits is None:
        valid[:] = False
    else:
        valid &= predicted >= limits[0]
        if limits[1] is not None:
            valid &= predicted <= limits[1]
        if reference and (limits[1] is None or reference[0] <= limits[1]):
            valid &= predicted >= reference[0]
    kept = w[valid] * red_count_weight(model['Z/件数'][ix[valid]])
    if not kept.size or kept.sum() ** 2 < 16 * (kept @ kept):
        return None
    values = predicted[valid]
    weights = (
        final_value_weights(values, kept, max(confirmed_value(tiles, facts), limits[0]))
        if entry == RICH_ROOM_ENTRY
        else kept / kept.sum()
    )
    return values, weights, ix[valid]


@lru_cache(maxsize=128)
def red_count_bounds(state):
    if not state.space:
        return None
    facts = with_outlines(state.facts, state.space)
    if state.space.covered_count is not None:
        n = state.space.covered_count
        facts = (*facts, ('全部/件数', n, n))
    return bounds(state.tiles, facts, state.rows, state.space.free_caps, metric=('件数', 'Z'))


@lru_cache(maxsize=192)
def with_red_count(state, count):
    limits = red_count_bounds(state)
    if not limits or count < limits[0] or count > limits[1]:
        return None
    if limits[0] == limits[1]:
        return state
    facts = tuple(f for f in state.facts if f[0] != 'Z/件数') + (('Z/件数', count, count),)
    space = state.space
    if space:
        space = space._replace(candidate_footprint=packing_footprint(state))
    return state._replace(facts=facts, space=space)


@lru_cache(maxsize=96)
def occupied_cell_options(state):
    if not state.space or (not state.tiles and not state.facts):
        return ()
    area = (
        covered_area(state)
        if state.space.covered_count is not None
        else bounds(
            state.tiles,
            with_outlines(state.facts, state.space),
            state.rows,
            state.space.free_caps,
            metric='area',
        )
    )
    if not area:
        return ()
    lo = max(1, sum(state.space.right_edges), math.ceil(area[0]))
    hi = min(12 * state.rows, math.floor(area[1]))
    pairs = grid_totals(state)
    if pairs is not None:
        return tuple(sorted({n for n, _ in pairs if lo <= n <= hi}))
    return tuple(range(lo, hi + 1))


@lru_cache(maxsize=96)
def with_occupied_cells(state, count):
    if count not in occupied_cell_options(state):
        return None
    facts = counted_averages((*state.facts, ('全部/占格', count, count)))
    return state._replace(facts=facts)


@lru_cache(maxsize=32)
def board_pockets(state):
    if not state.space or not state.space.anchors:
        return ()
    facts = with_outlines(state.facts, state.space)
    if state.space.covered_count is not None:
        n = state.space.covered_count
        facts = (*facts, ('全部/件数', n, n))
    slots, hidden = residual_pools(tuple(tile_indices(t) for t in state.tiles), facts)
    if any(not slot for slot in slots):
        return ()
    floors, widths = packing_footprint(state)
    return outline_pockets(
        state.space.anchors,
        slots,
        hidden,
        floors,
        widths,
        tuple(catalog_weights(sample_key(state))),
        tuple(bool(t[2]) for t in state.tiles),
    )


@lru_cache(maxsize=48)
def pocket_notes(state):
    notes = []
    weights = catalog_weights(sample_key(state))
    for pocket in board_pockets(state):
        bit = (pocket.cells & -pocket.cells).bit_length() - 1
        y, x = divmod(bit, 12)
        if not pocket.slots:
            ids = pocket.choices[pocket.cells][0][3]
            mean = weighted_item_value(ids, weights)
            notes.append(f'{y + 1}行{x + 1}列按占格推定还有 1 件 1 格藏品 · 候选表均价 {mean:,.0f}')
            continue
        if len(pocket.slots) < 2:
            continue
        cover = pocket.anchored_cover()
        if not cover:
            continue
        order = sorted(cover, key=lambda i: state.space.anchors[i][1::-1])
        sizes = ' + '.join(str(cover[i][0] * cover[i][1]) for i in order)
        notes.append(f'{y + 1}行{x + 1}列起，{len(order)} 个标记可铺满 {pocket.cells.bit_count()} 格（{sizes} 格）')
    return tuple(notes)


@lru_cache(maxsize=48)
def quick_board_projection(state, quantile=None):
    if not state.space or (not state.tiles and not state.facts):
        return None
    facts = with_outlines(state.facts, state.space)
    if state.space.covered_count is not None:
        facts = (*facts, ('全部/件数', state.space.covered_count, state.space.covered_count))
    caps = state.space.free_caps
    area = bounds(state.tiles, facts, state.rows, caps, metric='area')
    if not area:
        return None
    floors, widths = packing_footprint(state)
    profiles = board_profiles(floors, area, 64, np.random.default_rng(30279), widths)
    if floors != state.space.right_edges or widths[-1] == 0:
        facts = (*facts, ('全部/轮廓占格', sum(floors), sum(widths)))
    if not len(profiles):
        return None
    weights = (
        [bottom_empty_weight(row_mask(profile), state.space.bottom_history) for profile in profiles]
        if state.space.bottom_history
        else None
    )
    shapes = tuple((i, tuple(marginal.items())) for pocket in board_pockets(state) for i, marginal in pocket.shapes.items())
    target = PriorTarget(
        sample_key(state),
        float(np.average(profiles.sum(axis=1), weights=weights)),
        tuple(room_count_limits(state)),
        shapes,
        quantile,
        sum(not pocket.slots for pocket in board_pockets(state)),
    )
    return bounds(state.tiles, facts, state.rows, caps, metric=target)


def quick_board_value(state, quantile=None):
    result = quick_board_projection(state, quantile)
    return round((result.low + result.high) / 100) * 50 if result else None


@lru_cache(maxsize=48)
def table_budgets(state, limits):
    center = quick_board_value(state)
    if center is None or not limits or limits[1] is None:
        return ()
    low, high = limits
    cheap = quick_board_value(state, 0.2)
    rich = quick_board_value(state, 0.8)
    if cheap is None or rich is None:
        return ()
    cheap, rich = min(cheap, center), max(rich, center)
    t = (np.arange(100) + 0.5) / 100
    points = np.interp(
        t,
        [0.0, 0.2, 0.5, 0.8, 1.0],
        [max(low, cheap - (center - cheap)), cheap, center, rich, min(high, rich + (rich - center))],
    )
    return tuple(map(int, np.clip(np.rint(points / 50) * 50, low, high)))


class WarningSignals(NamedTuple):
    industrial: bool = False
    gold: bool = False
    high_value: tuple | None = None
    blue_green: tuple | None = None
    green_audio: bool = False


@lru_cache(maxsize=96)
def board_warning_signals(state):
    if not state.tiles and not state.facts:
        return WarningSignals()
    candidates = [np.asarray(tile_indices(tile), dtype=int) for tile in state.tiles]
    pools = [frozenset(ITEMS[i]['id'] for i in ids) for ids in candidates]
    purple = any(ids and ids <= HIGH_CABIN_PURPLES for ids in pools)
    gold = any(ids and ids <= CAUTION_GOLDS for ids in pools)
    facts = with_outlines(state.facts, state.space)
    caps = state.space.free_caps if state.space else ()
    covered = state.space.covered_count if state.space else None
    if covered is not None:
        facts = (*facts, ('全部/件数', covered, covered))
    industrial = bounds(state.tiles, facts, state.rows, caps, metric=('件数', SMALL_PURPLE_INDUSTRIAL)) if purple else None

    def count_range(metric):
        mask = WARNING_COUNT_MASKS[metric]
        matches = [mask[ids] for ids in candidates]
        known = sum(bool(len(m)) and m.all() for m in matches)
        if metric == GREEN_AUDIO_COUNT and known:
            return known, None
        if covered == len(candidates) and all(len(m) for m in matches):
            possible = sum(m.any() for m in matches)
            if possible == known:
                return known, known
        return bounds(state.tiles, facts, state.rows, caps, metric=metric) or (known, None)

    return WarningSignals(
        bool(industrial and industrial[0] >= 4),
        gold,
        count_range(HIGH_VALUE_COUNT),
        count_range(BLUE_GREEN_COUNT),
        count_range(GREEN_AUDIO_COUNT)[0] > 0,
    )


@lru_cache(maxsize=64)
def category_value_spans(state):
    facts = with_outlines(state.facts, state.space)
    if state.space and state.space.covered_count is not None:
        n = state.space.covered_count
        facts = (*facts, ('全部/件数', n, n))
    known = exact_subtotals(facts)
    widths = []
    for category in ('音像文件', '收藏纪念'):
        if category in known or (category + '/件数', 0, 0) in facts:
            widths.append((category, 0))
            continue
        band = bounds(state.tiles, facts, state.rows, state.space.free_caps if state.space else (), metric=(category,))
        widths.append((category, band[1] - band[0] if band and band[1] is not None else math.inf))
    if '工业物资' not in known and ('工业物资/件数', 0, 0) not in facts:
        band = bounds(state.tiles, facts, state.rows, state.space.free_caps if state.space else (), metric=SMALL_PURPLE_INDUSTRIAL)
        if band:
            widths.append((SMALL_PURPLE_INDUSTRIAL, band[1] - band[0] if band[1] is not None else math.inf))
    return tuple(widths)


@lru_cache(maxsize=64)
def grid_totals(state):
    mean = next((lo for key, lo, hi in state.facts if key == '全部/每格均价' and lo == hi and lo > 0), None)
    if mean is None or not state.rows:
        return None
    physical = with_outlines(state.facts, state.space)
    caps = state.space.free_caps if state.space else ()
    if state.space and state.space.covered_count is not None:
        physical = (*physical, ('全部/件数', state.space.covered_count, state.space.covered_count))
    area = bounds(state.tiles, physical, state.rows, caps, metric='area')
    prices = bounds(state.tiles, physical, state.rows, caps)
    if not area or not prices:
        return ()
    pairs = []
    for cells in range(max(1, area[0]), area[1] + 1):
        low, high = rounded_price_ticks(mean, cells)
        for ticks in range(low, high + 1):
            total = ticks * 50
            if total < prices[0]:
                continue
            if prices[1] is not None and total > prices[1]:
                continue
            pairs.append((cells, total))
    return tuple(pairs)


def grid_candidate_weights(state, pairs):
    floors, widths = packing_footprint(state)
    lower, upper = sum(floors), sum(widths)
    selected = [(n, v) for n, v in pairs if lower <= n <= upper] or pairs
    history = state.space.bottom_history if state.space else ()
    mass = np.ones(len(selected))
    if history:
        rng = np.random.default_rng(9327)
        for i, (n, _) in enumerate(selected):
            profiles = board_profiles(floors, (n, n), 24, rng, widths)
            if not len(profiles):
                continue
            mass[i] = np.mean([bottom_empty_weight(row_mask(p), history) for p in profiles])
    values, indices = np.unique([v for _, v in selected], return_inverse=True)
    mass = np.bincount(indices, weights=mass)
    return values, mass / mass.sum()


@lru_cache(maxsize=48)
def price_samples(state):
    if grid_totals(state) is not None:
        return None
    if state.turn < 2:
        samples = comparable_price_samples(state)
        if samples is not None:
            return samples
    live = live_price_samples(state, conditional=True)
    if live is not None:
        return live[0], live[1], None
    return None


def price_quantiles(state, prior_only=False):
    samples = comparable_price_samples(state) if prior_only else price_samples(state)
    if samples is None:
        return None
    return warehouse_quantiles(state, *samples)


def room_prior_quantiles(state, prior_only=False):
    ix, w, y, *_ = situation(state)
    if state[-1] == RICH_ROOM_ENTRY:
        band = price_quantiles(state, prior_only)
        if band is not None:
            return band[[0, 2]]
        w = final_value_weights(y, w, confirmed_value(*state[:2]))
    return warehouse_quantiles(state, y, w, ix)[[0, 2]]


@dataclass(frozen=True)
class PriceDistribution:
    mean: int
    bins: tuple
    reliability_pct: float | None = None
    effective_samples: float | None = None
    reliability_source: str = ''


class BoardHit(NamedTuple):
    mean: int
    support: tuple
    pct: float
    source: str

    @property
    def window(self):
        return expectation_window(self.mean)


def hit_label(pct, source):
    if source == '线索已确定':
        return '100%'
    if pct >= 99.0:
        return '超过 99%（粗估）'
    return f'约 {pct:.1f}%'


def expectation_window(mean):
    return (mean * (100 - FORECAST_TOLERANCE_PCT) + 99) // 100, mean * (100 + FORECAST_TOLERANCE_PCT) // 100


def board_hit_estimate(limits, reference, pairs=None, mean=None):
    if pairs is not None:
        if not pairs:
            return None
        values = sorted({int(value) for _, value in pairs})
        if mean is None:
            mean = round(sum(values) / len(values))
        left, right = expectation_window(mean)
        hits = sum(left <= value <= right for value in values)
        return BoardHit(
            mean,
            (values[0], values[-1]),
            100 * hits / len(values),
            '线索已确定' if hits == len(values) else '候选总价等权粗估',
        )
    low, high = limits or (0, None)
    tick = 50
    if reference:
        start = max(low, reference[0])
        end = min(high, reference[1]) if high is not None else reference[1]
        if (start + tick - 1) // tick <= end // tick:
            low, high = start, end
    if high is None:
        return None
    first, last = (int(low) + tick - 1) // tick, int(high) // tick
    if first > last:
        return None
    if mean is None:
        mean = (first + last) * tick // 2
    left, right = expectation_window(mean)
    hits = max(0, min(last, right // tick) - max(first, (left + tick - 1) // tick) + 1)
    proven = limits and limits[1] is not None and left <= limits[0] <= limits[1] <= right
    if not proven and hits == last - first + 1 and reference and limits and limits[1] is not None:
        return board_hit_estimate(limits, None, mean=mean)
    return BoardHit(
        mean,
        (first * tick, last * tick),
        100 * hits / (last - first + 1),
        '线索已确定' if proven else '盘面区间等权粗估',
    )


@lru_cache(maxsize=32)
def board_price_trials(state, conditional=False):
    return simulate_board(state, conditional)


def simulate_board(state, conditional, control=None):
    tiles, facts, _, rows, reference, space, _, entry = state
    if grid_totals(state) is not None:
        return None
    if not space or (not tiles and not facts) or len(space.anchors) != len(tiles):
        return None
    if not tiles and state.turn < 2:
        return None
    located = located_price_samples(state)
    batches = None
    if located is not None:
        values, weights, *_ = located
        if reference and state.turn < 2:
            keep = (values >= reference[0]) & (values <= reference[1])
            values, weights = values[keep], weights[keep]
            if weights.size:
                weights = weights / weights.sum()
        if weights.size and weights @ weights <= 0.0625:
            return values, weights, None
    if space.covered_count is not None:
        if not conditional:
            return None
        facts = (*facts, ('全部/件数', len(tiles), len(tiles)))
    elif not conditional and ('全部/件数', len(tiles), len(tiles)) in facts:
        return None
    item_weights = catalog_weights(sample_key(state))
    rng = np.random.default_rng(53073)
    physical = with_outlines(facts, space)
    if state.turn >= 2:
        area = bounds(tiles, physical, rows, space.free_caps, metric='area')
        if area is None:
            return None
    else:
        model = bank(sample_key(state))
        ix, w, *_ = situation(state)
        same = model['rows'][ix] == rows
        if 'occupied_rows' not in model:
            return None
        profiles = ix[same]
        profile_weights = w[same]
        if profile_weights.sum() <= 0:
            if not conditional:
                return None
            profiles = np.flatnonzero(model['rows'] == rows)
            if not profiles.size:
                return None
            profile_weights = np.ones(profiles.size)
        profile_weights = profile_weights / profile_weights.sum()
    pools, hidden = residual_pools(tuple(tile_indices(t) for t in tiles), physical)
    if any(not pool for pool in pools):
        return None
    limits = bounds(tiles, physical, rows, space.free_caps)
    if limits is None:
        return None
    confirmed = max(confirmed_value(tiles, facts), limits[0])

    def publish_first(values, mass):
        if reference and (limits[1] is None or reference[0] <= limits[1]):
            keep = values >= reference[0]
            values, mass = values[keep], mass[keep]
        if len(mass):
            control.publish((values, mass / mass.sum(), np.zeros(len(mass), int)))

    enumerated_trials = None
    n = next((int(lo) for k, lo, hi in facts if k == '全部/件数' and lo == hi), None)
    if conditional and state.turn >= 2 and tiles and n is not None and 0 <= n - len(tiles) <= 2:
        def publish_counted(values, mass):
            keep = (
                values >= reference[0]
                if reference and (limits[1] is None or reference[0] <= limits[1])
                else np.ones(len(values), bool)
            )
            if not keep.any():
                return
            values = values[keep]
            w = tail_weight(values, entry) * mass[keep]
            w = final_value_weights(values, w, confirmed) if entry == RICH_ROOM_ENTRY else w / w.sum()
            control.publish((values, w, None))

        exact = counted_price_trials(
            space.anchors,
            pools,
            hidden,
            facts,
            rows,
            n - len(tiles),
            area,
            item_weights,
            room_count_limits(state),
            domain=packing_footprint(state),
            history=space.bottom_history,
            control=control,
            corners=tuple(bool(t[2]) for t in tiles),
            progress=publish_counted if control else None,
        )
        if exact is not None:
            values, mass = exact
            if reference and (limits[1] is None or reference[0] <= limits[1]):
                keep = values >= reference[0]
                values, mass = values[keep], mass[keep]
            if len(mass):
                w = tail_weight(values, entry) * mass
                w = final_value_weights(values, w, confirmed) if entry == RICH_ROOM_ENTRY else w / w.sum()
                if len(w) >= 64 and w @ w <= 0.0625:
                    return values, w, None
                enumerated_trials = (values, w, np.arange(len(values)))
    accepted = []
    last_trials = None
    batch_size = 12 if control else 96
    attempts = 48 if control else (6 if conditional else 1)
    has_price = any(key.split('/')[1] in ('单件均价', '每格均价', '总价') for key, _, _ in facts)
    for attempt in range(attempts):
        if control:
            control.check()
        if control:
            strategy = (1, 2, 0)[attempt % 3] if has_price else 0
        else:
            strategy = int(attempt >= 2) + int(attempt >= 4)
        if state.turn >= 2:
            floors, widths = packing_footprint(state)
            row_ends = board_profiles(floors, area, batch_size, rng, widths)
        else:
            donors = rng.choice(profiles, batch_size, p=profile_weights)
            row_ends = model['occupied_rows'][donors, :rows]
        trials = partial_trials(
            space.anchors,
            pools,
            hidden,
            facts,
            row_ends,
            item_weights,
            room_count_limits(state),
            conditional=conditional,
            domain=packing_footprint(state),
            history=space.bottom_history,
            corners=tuple(bool(t[2]) for t in tiles),
            seed=43081 + attempt,
            board_only=state.turn >= 2,
            subtotals=strategy if state.turn >= 2 else 0,
            control=control,
            on_first=publish_first if control and not accepted else None,
        )
        if trials is None:
            continue
        values, batches, proposal_mass = trials
        if reference and (state.turn < 2 or limits[1] is None or reference[0] <= limits[1]):
            keep = values >= reference[0]
            if state.turn < 2:
                keep &= values <= reference[1]
            values, batches, proposal_mass = values[keep], batches[keep], proposal_mass[keep]
        if not values.size:
            continue
        accepted.append((values, batches + attempt * batch_size, proposal_mass))
        values, batches, mass = map(np.concatenate, zip(*accepted))
        weights = tail_weight(values, entry) * mass
        if entry == RICH_ROOM_ENTRY:
            weights = final_value_weights(values, weights, confirmed)
        weights = weights / weights.sum()
        last_trials = (values, weights, batches)
        if control:
            control.publish(last_trials)
        grouped = np.bincount(batches, weights=weights)
        if values.size >= 64 and grouped @ grouped <= 0.0625:
            return last_trials
    if state.turn >= 2:
        return last_trials if last_trials is not None else enumerated_trials
    return None


@lru_cache(maxsize=32)
def live_price_samples(state, conditional=False):
    trials = board_price_trials(state, conditional)
    if trials is None:
        return None
    values, weights, batches = trials
    if batches is not None:
        grouped = np.bincount(batches, weights=weights)
        if len(values) < 64 or grouped @ grouped > 0.0625:
            return None
    return trials


def simulated_hit_rate(state, mean):
    live = live_price_samples(state, conditional=state.turn >= 2 or comparable_price_samples(state) is None)
    if live is None:
        return None
    return trial_hit_rate(live, mean)


def trial_hit_rate(trials, mean):
    values, weights, batches = trials
    hit = np.abs(values - mean) <= mean * FORECAST_TOLERANCE_PCT / 100
    p = float(np.clip(weights[hit].sum(), 0, 1))
    if min(p, 1 - p) < 0.05 and min(p, 1 - p) / (weights @ weights) < 3:
        return None
    if batches is not None and min(p, 1 - p) < 0.05:
        side = np.bincount(batches, weights=weights * (hit if p < 0.5 else ~hit))
        if side.sum() ** 2 < 3 * (side @ side):
            return None
    return p * 100


def price_bins(values, weights):
    width = 1000000 if np.ptp(values) <= 8000000 else 2000000
    buckets = np.floor_divide(values, width).astype(int)
    first = int(buckets.min())
    mass = np.bincount(buckets - first, weights=weights)
    return tuple(((first + i) * width, (first + i + 1) * width, float(p)) for i, p in enumerate(100 * mass / mass.sum()))


def current_distribution(values, mass, source, limits=None, effective=None):
    mass = np.asarray(mass, dtype=float)
    mass = mass / mass.sum()
    values = np.asarray(values)
    mean = round(float(mass @ values))
    left, right = expectation_window(mean)
    pct = float(100 * mass[(values >= left) & (values <= right)].sum())
    bins = price_bins(values, mass)
    if limits and limits[1] is not None and left <= limits[0] <= limits[1] <= right:
        return PriceDistribution(mean, bins, 100.0, effective, '线索已确定')
    if source == '盘面格均候选' and left <= values.min() <= values.max() <= right:
        return PriceDistribution(mean, bins, 100.0, reliability_source='线索已确定')
    if source == '剩余一件候选表':
        return PriceDistribution(mean, bins, pct, reliability_source=source)
    if source != '盘面格均候选':
        coverage = board_hit_estimate(limits, None, mean=mean) if limits else None
        baseline = coverage.pct if coverage else 50.0
        regime = np.floor_divide(values - left, max(50, right - left + 1))
        _, index = np.unique(regime, return_inverse=True)
        shares = np.bincount(index, weights=mass)
        independent = 1.0 / float(shares @ shares)
        if effective:
            independent = min(independent, effective)
        pct = float((independent * pct + baseline) / (independent + 1.0))
    elif source == '盘面格均候选':
        fraction = np.mean((values >= left) & (values <= right)) * 100
        pct = (pct + fraction) / 2
    return PriceDistribution(mean, bins, pct, effective, source)


def summarize_trials(trials, limits):
    values, weights, batches = trials
    mass = np.bincount(batches, weights=weights) if batches is not None else weights
    effective = 1 / float(mass @ mass)
    if len(values) < 64 or effective < 16:
        return (int(values.min()), int(values.max())), None, effective
    low, high = weighted_quantiles(values, weights, [0.1, 0.9])
    band = (int(np.floor(low / 50)) * 50, int(np.ceil(high / 50)) * 50)
    mean = round(float(weights @ values))
    hit = board_hit_estimate(limits, None, mean=mean)
    return (
        band,
        PriceDistribution(mean, price_bins(values, weights), hit.pct if hit else None, effective, hit.source if hit else ''),
        effective,
    )


@lru_cache(maxsize=48)
def price_distribution(state, prior_only=False):
    tiles, facts, _, rows, _, space, _, entry = state
    if not tiles and not facts and not entry:
        return None
    limits = bounds(tiles, with_outlines(facts, space), rows, space.free_caps if space else ()) if tiles or facts else None
    pairs = grid_totals(state)
    if pairs is not None:
        if len(pairs) != 1:
            return None
        limits = (pairs[0][1], pairs[0][1])
    if limits and limits[0] == limits[1]:
        return PriceDistribution(limits[0], ((limits[0], limits[0], 100),), 100.0, reliability_source='线索已确定')
    samples = comparable_price_samples(state) if prior_only else price_samples(state)
    if samples is None:
        return None
    values, weights, _ = samples
    return current_distribution(values, weights, '首轮盘面推估' if state.turn < 2 else '本盘组合推演', limits)


@lru_cache(maxsize=48)
def valuation(state, preview=False):
    caption, band, limits = _valuation(state, preview)
    reference = state[4]
    if not band or not reference or caption in ('线索已确定', '全箱格均速算', '盘面与线索边界', '本盘模拟', '已算组合范围'):
        return caption, band, limits
    lower = math.ceil(reference[0] / 50) * 50
    upper = math.floor(reference[1] / 50) * 50
    if lower > upper or band[0] >= lower or (limits and limits[1] is not None and limits[1] < lower):
        return caption, band, limits
    if band[1] is not None and lower < band[1]:
        return caption, (lower, band[1]), limits
    if limits and limits[1] is not None:
        upper = min(upper, limits[1])
    return '按游戏参考暂估', (lower, upper), limits


def _valuation(state, preview=False):
    tiles, facts, _, rows, reference, space, _, entry = state
    if not tiles and not facts:
        if state.turn >= 2:
            if reference:
                return '游戏参考区间', reference, None
            return '待获取盘面', None, None
        if entry:
            prior = room_prior_quantiles(state, preview)
            return '场次初估', tuple(round(v / 50) * 50 for v in prior), None
        return ('游戏参考区间', reference, None) if reference else ('待获取线索', None, None)
    if not rows and any(k == '全部/每格均价' and lo == hi and lo > 0 for k, lo, hi in facts):
        whole = next(((lo, hi) for k, lo, hi in facts if k == '全部/总价' and lo == hi), None)
        if whole:
            return '线索已确定', whole, whole
        if not any(k == '全部/占格' and lo == hi for k, lo, hi in facts):
            return '已读格均价，正在确认盘面格数', None, None
    physical = with_outlines(facts, space)
    limits = bounds(tiles, physical, rows, space.free_caps if space else ())
    if limits is None:
        return '已读线索冲突', None, None
    pairs = grid_totals(state)
    if pairs is not None:
        if not pairs:
            return '已读线索冲突', None, None
        values = (pairs[0][1], pairs[-1][1])
        return ('线索已确定' if values[0] == values[1] else '全箱格均速算'), values, values
    if limits[0] == limits[1]:
        return '线索已确定', limits, limits
    if preview and state.turn >= 2:
        return '盘面与线索边界', limits, limits
    if state.turn >= 2:
        band = price_quantiles(state)
        if band is not None:
            return '本盘模拟', (int(np.floor(band[0] / 50)) * 50, int(np.ceil(band[2] / 50)) * 50), limits
        examples = board_price_trials(state, True)
        if examples is not None:
            values = examples[0]
            return '已算组合范围', (int(values.min()), int(values.max())), limits
        if reference:
            low = max(limits[0], reference[0])
            high = min(limits[1], reference[1]) if limits[1] is not None else reference[1]
            if low <= high:
                return '按游戏参考暂估', (low, high), limits
        return '线索可行范围', limits, limits
    normal, has_lower, has_lower_price = forecast_bounds(tiles, physical, rows, space.free_caps if space else ())
    typical = normal or limits
    lo, hi = typical
    fallback = ('线索可行范围', limits, limits)
    if reference:
        ref_low = int(np.ceil(reference[0] / 50)) * 50
        ref_high = int(np.floor(reference[1] / 50)) * 50
        provisional = (max(lo, ref_low), min(hi, ref_high) if hi is not None else ref_high)
        if provisional[0] <= provisional[1]:
            fallback = ('按游戏参考暂估', provisional, limits)
    if not has_lower or not has_lower_price:
        return fallback
    ix, w, y, x, obs, unsupported = situation(state)
    if entry and not facts and len(tiles) < 4:
        prior = room_prior_quantiles(state, preview)
        left = max(lo, round(prior[0] / 50) * 50)
        right = round(prior[1] / 50) * 50
        if hi is not None:
            right = min(right, hi)
        if left <= right:
            fallback = ('场次初估', (left, right), limits)
    priced = any('价' in k for k, _, _ in facts) or any(t[-1] for t in tiles)
    geometric = bool(space and tiles)
    numeric = bool(entry and facts and (priced or len(facts) >= 2))
    if not geometric and not numeric and (unsupported or (not priced and not facts and len(tiles) < 4)):
        return fallback
    quantiles = price_quantiles(state, preview)
    if quantiles is None:
        return fallback
    low, _, high = quantiles
    if high < lo or (hi is not None and low > hi):
        if not geometric and not numeric:
            return fallback
        width = max(50, high - low)
        low, high = (lo, lo + width) if high < lo else (hi - width, hi)
    low = max(lo, int(np.floor(low / 50)) * 50)
    high = int(np.ceil(high / 50)) * 50
    label = ('空间补估' if geometric else '按线索补估') if unsupported else '模型估值区间'
    return label, (low, min(high, hi) if hi is not None else high), limits


@lru_cache(maxsize=48)
def covered_area(state):
    tiles, facts, _, rows, _, space, _, _ = state
    if not space or space.covered_count is None:
        return None
    limits = (*with_outlines(facts, space), ('全部/件数', space.covered_count, space.covered_count))
    return bounds(tiles, limits, rows, space.free_caps, metric='area')


@lru_cache(maxsize=48)
def space_estimate(state, allow_located=True):
    tiles, facts, _, rows, _, space, _, entry = state
    if space is None:
        return None
    capacity = 12 * rows
    unseen = capacity - space.used
    floors, widths = packing_footprint(state)
    visual_tail = bool(widths[-1] == 0 or floors != space.right_edges or (floors[-1] and all(n == 12 for n in floors[:-1])))
    located = located_price_samples(state) if allow_located and not visual_tail else None
    if located is not None:
        _, weights, areas, _ = located
        low, high = weighted_quantiles(areas, weights, [0.1, 0.9])
        return capacity, space.used, (0, 0), (capacity - round(high), capacity - round(low))
    ix, w, _, _, _, _ = situation(state)
    model = bank(sample_key(state))
    mask_pred = ((model['masked'][ix] - model['space_center']) / model['space_scale']) @ model['space_coef']
    current = (
        (np.asarray(space.features)[: len(model['space_center'])] - model['space_center']) / model['space_scale']
    ) @ model['space_coef']
    known = {k: (lo, hi) for k, lo, hi in facts}

    def forecast(kind, col):
        hard = known.get('全部/' + kind)
        if hard is None:
            for family in (tuple(GRADES), CATEGORIES):
                if all(s + '/' + kind in known for s in family):
                    hard = tuple(map(sum, zip(*(known[s + '/' + kind] for s in family))))
                    break
        if hard is not None:
            return hard
        predicted = model['全部/' + kind][ix] + current[col] - mask_pred[:, col]
        return tuple(np.rint(weighted_quantiles(predicted, w, [0.1, 0.9])).astype(int))

    count = forecast('件数', 1)
    cells = forecast('占格', 2)
    area = bounds(tiles, with_outlines(facts, space), rows, space.free_caps, metric='area') if tiles or facts else (1, capacity)
    if area is None:
        return None
    if visual_tail:
        area = (max(area[0], sum(floors)), min(area[1], sum(widths)))
    min_empty = capacity - area[1]
    max_empty = capacity - area[0]
    tail = tail_distribution(state, allow_located) if not visual_tail else None
    if tail is not None:
        weighted_cells = tail[1]
        cells = weighted_cells
    if min_empty <= DEFAULT_EMPTY_CELLS:
        max_empty = min(max_empty, DEFAULT_EMPTY_CELLS)
    contour_empty = capacity - sum(space.outer_edges)
    if min_empty <= contour_empty:
        max_empty = min(max_empty, contour_empty)
    empty = (
        (capacity - area[1], capacity - area[0])
        if visual_tail
        else tuple(int(np.clip(capacity - v, min_empty, max_empty)) for v in reversed(cells))
    )
    extension = 0
    for tile in tiles:
        if tile[0]:
            continue
        matches = tile_indices(tile)
        extension += max((ITEMS[i]['w'] * ITEMS[i]['h'] - 1 for i in matches), default=0)
    largest = max((w * h for (w, h), cap in zip(SHAPES, space.free_caps) if cap), default=1)
    min_hidden = max(0, math.ceil((area[0] - space.used - extension) / largest))
    max_hidden = unseen - min_empty
    hidden = tuple(int(np.clip(v - len(tiles), min_hidden, max_hidden)) for v in count)
    covered = covered_area(state)
    if covered is not None:
        empty = tuple(int(np.clip(v, capacity - covered[1], capacity - covered[0])) for v in empty)
        hidden = (0, 0)
    return capacity, space.used, hidden, empty


def tail_estimate(state):
    result = tail_distribution(state)
    return result[:2] if result is not None else None


@lru_cache(maxsize=48)
def tail_distribution(state, allow_located=True):
    tiles, facts, _, rows, _, space, _, entry = state
    if not space or not space.dark_tail:
        return None
    located = located_price_samples(state) if allow_located else None
    if located is not None and located[3] is not None:
        _, weights, areas, last = located
        mass = np.bincount(areas, weights=weights)
        return (
            float(weights[last <= rows - space.dark_tail].sum()),
            tuple(weighted_quantiles(areas, weights, [0.1, 0.9])),
            float(weights @ areas),
            int(np.argmax(mass)),
        )
    model = bank(sample_key(state))
    if 'occupied_rows' not in model:
        return None
    ix, w, *_ = situation(state)
    profiles = model['occupied_rows'][ix, :rows]
    cells = profiles.sum(axis=1)
    area = covered_area(state) or bounds(tiles, with_outlines(facts, space), rows, space.free_caps, metric='area')
    if not area:
        return None
    upper = profiles[:, : -space.dark_tail].sum(axis=1)
    fits = (model['rows'][ix] == rows) & (cells >= area[0]) & (cells <= area[1])
    if space.closed_suffix >= 0:
        fits &= cells >= sum(space.right_edges)
        logp, blank = dark_tail_evidence(state, model, ix)
        fits &= np.isfinite(logp)
    else:
        fits &= upper >= sum(space.right_edges)
        blank = ~profiles[:, -space.dark_tail :].any(axis=1)
    weights = w[fits]
    if not weights.size or weights.sum() ** 2 < 16 * (weights @ weights):
        if space.closed_suffix < 0:
            return None
        last = model['rows'].astype(int) - 1
        all_ix = np.arange(len(last))
        edge = 12 - space.closed_suffix
        above = model['occupied_rows'][all_ix, last - 1].astype(int)
        below = model['occupied_rows'][all_ix, last].astype(int)
        mapped = sum(space.right_edges) + above - edge + below
        ok = (above >= edge) & (mapped >= area[0]) & (mapped <= area[1]) & (model['全部/件数'] >= len(tiles))
        for g in ('S', 'Z'):
            ok &= model[g + '/件数'] >= sum(t[2] == g for t in tiles)
        ix = all_ix[ok]
        if len(ix) < 16:
            return None
        prior = np.full((space.closed_suffix + 1, 13), 0.5)
        np.add.at(prior, (above[ix] - edge, below[ix]), model['case_weight'][ix])
        left, miss, shapes = tail_item_pool(state, model, ix)
        for a, b in np.ndindex(prior.shape):
            pieces = pocket_items(a, b, edge, shapes)
            valid = area[0] <= sum(space.right_edges) + a + b <= area[1]
            prior[a, b] *= (
                np.average((pieces <= left) * (miss**pieces), weights=model['case_weight'][ix]) if valid else 0
            )
        if not prior.any():
            return None
        a, b = np.indices(prior.shape)
        cells = (sum(space.right_edges) + a + b).ravel()
        blank = b.ravel() == 0
        weights = prior.ravel()
    else:
        cells = cells[fits]
        blank = blank[fits]
    weights = weights / weights.sum()
    mass = np.bincount(cells, weights=weights, minlength=12 * rows + 1)
    return (
        float(weights[blank].sum()),
        tuple(np.searchsorted(mass.cumsum(), [0.1, 0.9])),
        float(np.arange(len(mass)) @ mass),
        int(np.argmax(mass)),
    )


def forecast_center(interval, caption, center=None):
    low, high = interval
    if high is None or caption == '线索可行范围':
        return low
    if center is None:
        return (low + high) // 2
    return int(np.clip(round(center), low, high))


@dataclass(frozen=True)
class FinalQuote:
    text: str
    bid: int | None = None
    band: tuple | None = None
    costs: int | None = None
    conservative: int | None = None
    recovery: int | None = None


def final_quote(interval, caption, entry, final, spent, wallet, center=None):
    if not interval:
        return FinalQuote('终拍报价 · 等待有效估值')
    if entry not in ROOMS:
        return FinalQuote('终拍报价 · 请选择新贵场或富豪场')
    opening, step = price_grid(final, entry)
    highest = final.get('highest')
    if highest and final.get('preview') and (highest - final['preview']) % step:
        return FinalQuote('终拍报价 · 正在核对档位')
    if spent is None:
        return FinalQuote('终拍报价 · 等待确认本局投入')
    projected = forecast_center(interval, caption, center)
    costs = entry + spent

    def floor_tick(value):
        return opening + (value - opening) // step * step

    safe = floor_tick(interval[0] - costs)
    if caption == '仅按已证下限':
        cap = safe if wallet is None else min(safe, floor_tick(wallet))
        if cap < opening:
            return FinalQuote('按已证下限，当前没有保本报价档', costs=costs)
        text = f'按已证下限，保本报价上限 {cap:,}'
        if highest and highest + step > cap:
            text += ' · 下一档已超出'
        return FinalQuote(text, costs=costs, conservative=cap)
    recovery = max(opening, floor_tick(projected + 4 * costs + step - 1))
    safe_text = f'{safe:,}' if safe >= opening else '无可报档'
    info = f'按估值下沿不亏上限 {safe_text}\u3000·\u3000落拍回本成交价 ≥ {recovery:,}'
    cap = floor_tick(projected - costs - 1)
    if wallet is not None:
        cap = min(cap, floor_tick(wallet))
    first = highest + step if highest else opening
    band = None
    bid = None
    if final.get('leading') and highest:
        message = f'已领先 {highest:,} · 保持当前价'
    elif final.get('seconds') == 0:
        message = '出价已结束'
    elif final.get('left') == 0:
        message = '出价次数已用完'
    elif highest is None:
        message = '当前最高价待读取'
    elif cap < first:
        message = f'停手 · 下一可报档 {first:,} 超出盈利区间或余额'
    else:
        band = (first, cap)
        label = f'{first:,}' if first == cap else f'{first:,} ～ {cap:,}'
        if highest and 'leading' not in final:
            message = '等待确认领先席位'
        elif wallet is None:
            message = '余额待读取'
        elif final.get('left') is None or final.get('seconds') is None:
            message = '等待确认出价次数与倒计时'
        else:
            bid = first
            message = f'建议出价 {bid:,}'
            if bid > safe:
                message += ' · 低估值下可能亏损'
        message += f'\n预计盈利可报档 {label}'
    return FinalQuote(message + '\n' + info, bid, band, costs, safe if safe >= opening else None, recovery)


def final_range(interval, caption, entry, final, spent, wallet, center=None):
    return final_quote(interval, caption, entry, final, spent, wallet, center).text


@lru_cache(maxsize=64)
def baseline(state, skill, turn):
    ix, w, y, x, _, unsupported = situation(state)
    model = bank(sample_key(state))
    anchor = model['anchors'][ix, skill, turn - 1]
    x = np.column_stack((x, anchor))
    return ix, w, y, x, crossfit(x, y, w), unsupported


@lru_cache(maxsize=768)
def marginal_outcome(state, skill, turn, cid, subtotal, bonus, obtained=(), known_features=(), revealed=()):
    ix, w, y, x, before, unsupported = baseline(state, skill, turn)
    model = bank(sample_key(state))
    if obtained or known_features:
        x = np.column_stack([x, *(model[str(c)][ix] for c in (*obtained, *known_features))])
        before = crossfit(x, y, w)
    base = [x, model['bonus'][ix]] if bonus else [x]
    prior_error = np.abs(y - before)
    opening, step = price_grid({}, state[-1])
    levels = weighted_quantiles(y, w, np.linspace(0.1, 0.9, 9))[:, None] * np.array([0.8, 1.0, 1.2])
    ticks = (opening + np.maximum(0, np.ceil((levels - opening) / step)) * step).ravel()
    old_pay = payoff(before, y, ticks, step)
    card = rule(TEXT[cid]) if cid else None
    if skill == 2 and card and card.scope in ('C', 'B', 'A') and card.measure in ('总价', '单件均价', '每格均价'):
        free = [model[g + '/' + k][ix] for g in 'CBA' for k in ('件数', '占格')]
        grade_x = np.column_stack((x, *free))
        before = crossfit(grade_x, y, w)
        prior_error = np.abs(y - before)
        group_total = model[card.scope + '/总价'][ix]
        change = group_total - crossfit(grade_x, group_total, w)
        tiles, facts = state[:2]
        group = [tile for tile in tiles if tile[2] == card.scope]
        if (card.scope + '/件数', len(group), len(group)) in facts:
            low = high = 0.0
            for tile in group:
                candidates = tile_indices(tile)
                if not candidates:
                    break
                prices = [ITEMS[i]['price'] for i in candidates]
                center = weighted_item_value(candidates, model['item_weight'])
                low += min(prices) - center
                high += max(prices) - center
            else:
                change = np.clip(change, low, high)
        after = before + change
        effect = prior_error - np.abs(y - after)
        decision_gain = w @ (payoff(after, after, ticks, step) - payoff(before, after, ticks, step))
    elif (
        skill == 2
        and card
        and card.take
        and card.scope == '全部'
        and card.fields == ('shape',)
        and not card.select
        and not obtained
        and not bonus
    ):
        proxy = model[str(cid)][ix, 1]
        count = np.maximum(1, model['全部/件数'][ix])
        free_grades = GRADES[: min(3, turn)]
        known = sum(model[g + '/件数'][ix] for g in free_grades)
        known += sum(bool(t[0]) and t[2] not in free_grades for t in state[0])
        known_positions = np.maximum(known, len(state[0]))
        unseen = np.maximum(count - known_positions, 0)
        fresh = np.minimum(unseen, card.take)
        partial = np.maximum(0, known_positions - known)
        new_fraction = (fresh + (card.take - fresh) * partial / np.maximum(known_positions, 1)) / card.take
        after = before + (proxy - crossfit(x, proxy, w)) * new_fraction
        effect = prior_error - np.abs(y - after)
        decision_gain = w @ (payoff(after, after, ticks, step) - payoff(before, after, ticks, step))
    elif card and card.categories and revealed:
        existing = dict(revealed)
        effects = []
        gains = []
        for selected in combinations(CATEGORIES, card.categories):
            columns = []
            for cat in selected:
                old = set(existing.get(cat, ()))
                if set(card.fields) <= old:
                    continue
                if 'id' in card.fields:
                    columns.append(cat + '/总价')
                if 'q' in card.fields and ('q' not in old or 'cat' not in old):
                    columns.append(cat + '/已知品质')
                if 'shape' in card.fields and ('shape' not in old or 'cat' not in old):
                    columns.append(cat + '/已知轮廓')
                if 'cat' not in old:
                    columns.append(cat + '/件数')
            features = [model[k][ix] for k in columns if k not in known_features]
            after = crossfit(np.column_stack(base + features), y, w) if features or bonus else before
            effects.append(prior_error - np.abs(y - after))
            gains.append(w @ (payoff(after, y, ticks, step) - old_pay))
        effect = np.mean(effects, axis=0)
        decision_gain = np.mean(gains)
    else:
        if cid:
            base.append(model[subtotal][ix, None] if subtotal else model[str(cid)][ix])
        after = crossfit(np.column_stack(base), y, w)
        effect = prior_error - np.abs(y - after)
        decision_gain = w @ (payoff(after, y, ticks, step) - old_pay)
    mean = w @ effect
    se = np.sqrt(np.sum((w * (effect - mean)) ** 2))
    return max(0, round(mean - se)), max(0, round(decision_gain)), unsupported


def marginal(state, skill, turn, cid, subtotal, bonus):
    gain, _, sparse = marginal_outcome(state, skill, turn, cid, subtotal, bonus)
    return gain, sparse


def offers_for(frame, session, state, limits, *, marks=None):
    offers = frame.get('offers', [])
    if frame['stage'] not in ('线索购买', '线索拍卖') or not offers:
        return []
    personal = frame['stage'] == '线索购买'
    if personal and personal_exhausted(offers):
        return []
    if not personal and frame.get('public_used'):
        return []
    turn = min(4, max(1, session.turn or 1))
    skill = ROLES.get(session.roles[0], 0)
    exact = limits is not None and limits[1] == limits[0]
    facts = {}
    for key, lo, hi in state[1]:
        if lo == hi:
            scope, kind = key.split('/')
            facts.setdefault(scope, {})[kind] = lo
    seen = {text.rstrip('。.') for _, _, text in session.messages}
    coverage = frame.get('category_coverage', {})
    fields = {'品质': 'q', '品类': 'cat', '轮廓': 'shape', '完整信息': 'id'}
    covered_fields = {cat: {fields[v] for v in attrs if v in fields} for cat, attrs in coverage.items()}
    visible = session.marks if marks is None else marks
    known_features = []
    for cat, attrs in covered_fields.items():
        named = [m for m in visible if m.get('cat') == cat]
        if not named or facts.get(cat, {}).get('件数') != len(named):
            continue
        for field, key in (('q', '已知品质'), ('shape', '已知轮廓')):
            if field in attrs and all(m.get('q') if field == 'q' else m.get('w') and not m.get('dashed') for m in named):
                known_features.append(cat + '/' + key)
    known_features = tuple(sorted(known_features))
    revealed = tuple(sorted((c, tuple(sorted(v))) for c, v in covered_fields.items()))
    history = tuple(cid for cid in frame.get('purchase_history', ()) if cid in TEXT)
    last_family = family(rule(TEXT[history[-1]])) if history else 0
    learned = {} if exact else sequence_returns(state, skill, turn, len(history), last_family, not personal)
    rows = []
    bought = tuple(
        sorted(
            {
                o['id']
                for o in offers
                if personal and o.get('obtained') and o.get('id') in TEXT and rule(TEXT[o['id']]).take
            }
        )
    )
    for o in offers:
        if o.get('obtained') or o.get('won') or o.get('locked'):
            continue
        cid = o.get('id')
        cost = o.get('cost')
        row = dict(slot=o['slot'], cid=cid, cost=cost, gain=None, reason='', eligible=False, conditional=False)
        rows.append(row)
        if cid not in TEXT:
            row['reason'] = '待识别'
            continue
        e = rule(TEXT[cid])
        group = facts.get(e.scope, {})
        supplied = role_covers(skill, turn, e)
        reveal_turn = miyabi_reveal_turn(e) if skill == 2 else None
        scheduled = reveal_turn is not None and reveal_turn > turn
        grade_price = skill == 2 and e.scope in ('C', 'B', 'A') and e.measure in ('总价', '单件均价', '每格均价')
        scope_cats = (e.scope,) if e.scope in CATEGORIES else CATEGORIES
        repeated = (
            e.fields
            and not e.measure
            and not e.select
            and all(set(e.fields) <= covered_fields.get(cat, set()) for cat in scope_cats)
        )
        observed = repeated or covered(e, visible, facts) or (not e.take and not e.categories and TEXT[cid].rstrip('。.') in seen)
        redundant = observed or supplied or scheduled
        bonus = not personal and skill == 6
        if not personal and o.get('who') == 1:
            row['reason'] = '领先'
            continue
        row.update(available=True, eligible=True)
        if exact or (redundant and not bonus):
            if repeated and not exact:
                attrs = '、'.join(v for v, k in fields.items() if k in e.fields)
                row['detail'] = '整类' + ('完整信息' if 'id' in e.fields else attrs) + '已知'
            if reveal_turn and not exact:
                row['detail'] = f'第{reveal_turn}回合技能可得' if scheduled else '技能已揭示'
            row.update(
                gain=0,
                gross=0,
                redundant=True,
                reason='总值已知' if exact else ('已覆盖' if observed else row.get('detail', '本回合技能已提供')),
            )
            continue
        other = {'单件均价': '件数', '件数': '单件均价', '每格均价': '占格', '占格': '每格均价'}.get(e.measure)
        paired = other in group
        gain, gross, sparse = marginal_outcome(
            state,
            skill,
            turn,
            0 if redundant else cid,
            e.scope + '/总价' if paired else '',
            bonus,
            tuple(c for c in bought if c != cid),
            known_features,
            revealed if e.categories else (),
        )
        counted_category = e.scope in CATEGORIES and '件数' in group
        if counted_category and not redundant and e.measure in ('单件均价', '总价'):
            samples = comparable_price_samples(state) if state.turn < 2 else None
            _, draws = category_draws(state[0], state[1], sample_key(state))
            if samples is not None and samples[2] is not None and draws and e.scope in draws:
                values, weights, indices = samples
                group_prices = draws[e.scope][indices]
                center = weights @ values
                informed = center + group_prices - (weights @ group_prices)
                opening, step = price_grid({}, state[-1])
                ticks = (
                    opening
                    + np.maximum(
                        0,
                        np.ceil((weighted_quantiles(values, weights, np.linspace(0.1, 0.9, 15)) - opening) / step),
                    )
                    * step
                )
                increase = weights @ (
                    payoff(informed, values, ticks, step) - payoff(np.full_like(values, center), values, ticks, step)
                )
                extra = marginal_outcome(state, skill, turn, 0, '', True)[1] if bonus else 0
                gross = max(0, round(increase)) + extra
        elif not redundant and not grade_price and not paired and not (e.categories and revealed):
            estimate, confidence = learned[cid]
            card_only = (
                marginal_outcome(state, skill, turn, cid, '', False, tuple(c for c in bought if c != cid), known_features)[1]
                if bonus
                else gross
            )
            weight = confidence if sparse else confidence / (1 + confidence)
            gross = max(0, round(gross + weight * (estimate - card_only)))
        row.update(
            gain=gain,
            gross=gross,
            conditional=sparse,
            reason='可核算同组小计' if paired else ('仅计技能赠送' if redundant else ('近似估算' if sparse else '')),
            structural=(
                4
                if paired or e.measure == '总价'
                else (3 if 'id' in e.fields or '均价' in e.measure else (2 if e.measure else 1))
            ),
        )
        if grade_price:
            row['detail'] = '仅补组内价差'
        row['novelty'] = novelty(
            TEXT[cid],
            session.marks if marks is None else marks,
            [dict(scope=k.split('/')[0], kind=k.split('/')[1]) for k, lo, hi in state[1] if lo == hi],
        )
    for r in rows:
        if not r.get('available'):
            continue
        better = rule(TEXT[r['cid']])
        less = [b for b in rows if b['cid'] in TEXT and reveals_more(better, rule(TEXT[b['cid']]))]
        r['dominates'] = len(less)
        if r.get('redundant'):
            continue
        r['gain'] = max([r['gain']] + [b['gain'] for b in less if b['gain'] is not None])
        r['gross'] = max([r['gross']] + [b['gross'] for b in less if 'gross' in b])

    def priority(r):
        return (
            r['eligible'],
            r.get('gross', 0),
            not r.get('redundant'),
            r.get('dominates', 0),
            r['gain'] or 0,
            r.get('novelty', 0),
            -r['slot'],
        )

    return sorted(rows, key=priority, reverse=True)
