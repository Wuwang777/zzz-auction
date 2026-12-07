"""Conditional catalog draws for the displayed forecast's hit probability."""

from functools import lru_cache
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from random import Random
import numpy as np
from math import comb, gcd

from .calculator_space import (
    DEFAULT_EMPTY_CELLS,
    ITEMS,
    bottom_empty_weight,
    row_mask,
    anchor_starts,
)
from .clue_rules import CATEGORIES, GRADES
from .calculator_rooms import red_count_weight
from .calculator_pockets import outline_pockets

PRICE = np.array([i["price"] for i in ITEMS])
AREA = np.array([i["w"] * i["h"] for i in ITEMS])
GRADE = np.array([GRADES.index(i["q"]) for i in ITEMS])
CATEGORY = np.array([CATEGORIES.index(i["cat"]) for i in ITEMS])
HIGH_VALUE_CATEGORY_GOLD_RED = (GRADE >= 3) & np.isin(
    CATEGORY, [CATEGORIES.index(c) for c in ("收藏纪念", "音像文件")]
)


def rounded_price_ticks(mean, units):
    cents = int(round(mean * 100))
    return (
        ((2 * cents - 1) * units + 9999) // 10000,
        ((2 * cents + 1) * units) // 10000,
    )


@lru_cache(maxsize=64)
def catalog_mask(scope):
    if scope == "全部":
        return np.ones(len(ITEMS), bool)
    if scope == "金红":
        return GRADE >= 3
    if scope in tuple(GRADES):
        return GRADE == GRADES.index(scope)
    if scope in CATEGORIES:
        return CATEGORY == CATEGORIES.index(scope)
    if scope.endswith("格") and scope[:-1].isdigit():
        return AREA == int(scope[:-1])
    return None


@lru_cache(maxsize=128)
def receipt_candidates(facts):
    known = {key: v for key, v, hi in facts if v == hi}
    allowed = np.ones(len(ITEMS), bool)
    for key, total in known.items():
        scope, kind = key.split("/")
        if kind != "总价" or scope + "/件数" not in known:
            continue
        n = int(known[scope + "/件数"])
        if not 1 <= n <= 4:
            continue
        mask = catalog_mask(scope)
        if mask is None:
            continue
        area = known.get(scope + "/占格")
        eligible = mask & (PRICE <= total)
        if area is not None:
            eligible &= AREA <= area + 1 - n
        ids = np.flatnonzero(eligible)
        if comb(len(ids) + n - 1, n) > 60000:
            continue
        possible = set()
        for group in combinations_with_replacement(ids, n):
            if sum(PRICE[i] for i in group) != total:
                continue
            if area is not None and sum(AREA[i] for i in group) != area:
                continue
            possible.update(group)
        keep = ~mask
        keep[list(possible)] = True
        allowed &= keep
    return tuple(allowed)


@lru_cache(maxsize=256)
def residual_pools(pools, facts, hidden=None):
    allowed = np.asarray(receipt_candidates(facts)).copy()
    quotas = []
    hidden_allowed = allowed.copy()
    for key, _, high in facts:
        scope, kind = key.split("/")
        mask = catalog_mask(scope)
        if mask is None:
            continue
        if kind == "最高品质":
            allowed &= ~(mask & (GRADE > high))
        elif kind == "隐藏件数" and high < 1:
            hidden_allowed &= ~mask
        elif kind == "件数":
            quotas.append((mask, high))
    slots = [np.asarray(pool, dtype=int) for pool in pools]
    slots = [ids[allowed[ids]] for ids in slots]
    while all(len(ids) for ids in slots):
        changed = False
        for mask, high in quotas:
            reserved = [bool(mask[ids].all()) for ids in slots]
            if sum(reserved) < high:
                continue
            hidden_allowed &= ~mask
            for j, ids in enumerate(slots):
                if reserved[j] or not mask[ids].any():
                    continue
                slots[j] = ids[~mask[ids]]
                changed = True
        if not changed:
            break
    hidden_ids = np.arange(len(ITEMS)) if hidden is None else np.asarray(hidden, dtype=int)
    return (
        tuple(tuple(map(int, ids)) for ids in slots),
        tuple(map(int, hidden_ids[(hidden_allowed & allowed)[hidden_ids]])),
    )


def compatible_trials(picks, facts, visible):
    grades = GRADE[picks]
    prices = PRICE[picks]
    areas = AREA[picks]
    valid = np.ones(picks.shape[1], bool)
    for key, lo, hi in facts:
        scope, kind = key.split("/")
        eligible = catalog_mask(scope)
        if eligible is None:
            return np.zeros_like(valid)
        mask = eligible[picks]
        if kind == "隐藏件数":
            value = mask[visible:].sum(axis=0)
        elif kind == "件数":
            value = mask.sum(axis=0)
        elif kind in ("占格", "轮廓占格"):
            value = (areas * mask).sum(axis=0)
        elif kind == "总价":
            value = (prices * mask).sum(axis=0)
        elif kind in ("单件均价", "每格均价"):
            units = mask.sum(axis=0) if kind == "单件均价" else (mask * areas).sum(axis=0)
            subtotal = (mask * prices).sum(axis=0)
            if lo == hi:
                lower, upper = rounded_price_ticks(lo, units)
                valid &= ((units > 0) | (lo == 0)) & (subtotal >= 50 * lower) & (subtotal <= 50 * upper)
                continue
            value = subtotal / np.maximum(1, units)
            lo -= 0.005
            hi += 0.005
        elif kind == "最高品质":
            value = np.where(mask, grades, -1).max(axis=0)
        elif kind in ("最高品质单件占格", "最高品质单价", "占格最多单价"):
            rank = areas if kind == "占格最多单价" else grades
            field = areas if kind == "最高品质单件占格" else prices
            top = np.where(mask, rank, -1).max(axis=0)
            valid &= (mask & (rank == top) & (field >= lo) & (field <= hi)).any(axis=0)
            continue
        else:
            return np.zeros_like(valid)
        valid &= (value >= lo) & (value <= hi)
    return valid


@lru_cache(maxsize=4096)
def shape_groups(pool):
    groups = {}
    for i in pool:
        a = ITEMS[i]
        groups.setdefault((a["w"], a["h"]), []).append(i)
    return tuple((shape, tuple(group)) for shape, group in groups.items())


@lru_cache(maxsize=32768)
def rectangle(x, y, w, h):
    return sum(((1 << w) - 1) << (12 * j + x) for j in range(y, y + h))


def outside_cells(widths):
    return sum((4095 ^ ((1 << int(w)) - 1)) << (12 * y) for y, w in enumerate(() if widths is None else widths))


def counted_layouts(
    anchors,
    pools,
    hidden_pool,
    facts,
    rows,
    missing,
    area_limits,
    control=None,
    domain=None,
    history=(),
    corners=(),
):
    floors, widths = domain or ((), ())
    required = sum(((1 << w) - 1) << (12 * y) for y, w in enumerate(floors))
    blocked = outside_cells(widths)
    fixed = 0
    for x, y, w, h in anchors:
        w, h = w or 1, h or 1
        if x < 1 or y < 1 or x + w > 13 or y + h > rows + 1:
            return {}
        rect = rectangle(x - 1, y - 1, w, h)
        if (fixed | blocked) & rect:
            return {}
        fixed |= rect
    shape_pools = [dict(shape_groups(p)) for p in pools]
    hidden_shapes = dict(shape_groups(hidden_pool))
    selected = [(w, h) for _, _, w, h in anchors]
    free_options = {}
    for i, (x, y, w, h) in enumerate(anchors):
        if w:
            continue
        bit = rectangle(x - 1, y - 1, 1, 1)
        options = []
        for w, h in shape_pools[i]:
            for col in anchor_starts(x, w, 12, corners and corners[i]):
                for row in anchor_starts(y, h, rows, corners and corners[i]):
                    extra = rectangle(col, row, w, h) ^ bit
                    if (fixed | blocked) & extra:
                        continue
                    options.append((i, (w, h), extra))
        free_options[i] = options
    hidden = (
        [
            (-1, (w, h), r)
            for w, h in hidden_shapes
            for x in range(13 - w)
            for y in range(rows + 1 - h)
            if not ((fixed | blocked) & (r := rectangle(x, y, w, h)))
        ]
        if missing
        else []
    )
    size_limits = []
    for key, lo, hi in facts:
        scope, kind = key.split("/")
        if not (scope.endswith("格") and scope[:-1].isdigit()):
            continue
        area = int(scope[:-1])
        if kind == "单件均价" and lo == hi:
            sizes = {
                n
                for n in range(1, len(anchors) + missing + 1)
                if abs(round(lo * n / 50) * 50 - lo * n) <= 0.005 * n + 1e-07
            }
        elif kind == "件数":
            sizes = set(range(int(np.ceil(lo)), int(hi) + 1))
        else:
            continue
        size_limits.append((area, sizes))

    def gaps(mask):
        result = 0
        for y in range(rows):
            row = (mask >> (12 * y)) & 4095
            result |= ((1 << row.bit_length()) - 1 - row) << (12 * y)
        return result

    layouts = {}
    visits = 0

    def budget():
        nonlocal visits
        visits += 1
        if control and visits % 128 == 0:
            control.check()
        if visits > 150000:
            raise OverflowError

    def save(mask, extras):
        if (required & ~mask) or not (area_limits[0] <= mask.bit_count() <= area_limits[1]):
            return
        shapes = (*selected, *sorted(extras))
        if any(sum(w * h == area for w, h in shapes) not in sizes for area, sizes in size_limits):
            return
        layouts[shapes] = layouts.get(shapes, 0) + bottom_empty_weight(mask, history)

    def place(mask, remaining, extras):
        budget()
        if mask.bit_count() > area_limits[1]:
            return
        available = {i: [p for p in free_options[i] if not (mask & p[2])] for i in remaining}
        best = min(available.values(), key=len) if available else None
        if best == []:
            return
        count = missing - len(extras)
        unseen = [p for p in hidden if not (mask & p[2])] if count else []
        if len(unseen) < count:
            return
        needed = gaps(mask)
        if best is None and not needed:
            if not count:
                save(mask, extras)
                return
            for group in combinations(unseen, count):
                budget()
                filled = mask
                for _, shape, rect in group:
                    if filled & rect:
                        break
                    filled |= rect
                else:
                    if gaps(filled):
                        continue
                    save(filled, extras + [p[1] for p in group])
            return
        while needed:
            bit = needed & -needed
            hits = [p for opts in available.values() for p in opts if p[2] & bit]
            hits.extend(p for p in unseen if p[2] & bit)
            if not hits:
                return
            if best is None or len(hits) < len(best):
                best = hits
            needed ^= bit
        for i, shape, rect in best:
            if i < 0:
                place(mask | rect, remaining, extras + [shape])
            else:
                selected[i] = shape
                place(mask | rect, remaining - {i}, extras)

    try:
        place(fixed, set(free_options), [])
    except OverflowError:
        return None
    return layouts


def condition_prices(picks, slots, clues, options, item_weights, rng):
    mass = np.ones(picks.shape[1])
    used = np.zeros(len(ITEMS), bool)
    for scope, kind, target in clues:
        eligible = catalog_mask(scope)
        if eligible is None or np.any(used & eligible):
            continue
        candidates = [
            (len(options[g]), i)
            for i, g in enumerate(slots)
            if len(options[g]) > 1 and eligible[list(g)].all()
        ]
        if not candidates:
            continue
        _, i = max(candidates)
        group = slots[i]
        mask = eligible[picks]
        subtotal = (PRICE[picks] * mask).sum(axis=0) - PRICE[picks[i]]
        units = (
            1
            if kind == "总价"
            else (mask.sum(axis=0) if kind == "单件均价" else (AREA[picks] * mask).sum(axis=0))
        )
        required = (np.rint((target * units - subtotal) / 50) * 50).astype(int)
        group_mass = item_weights[list(group)].sum()
        for price in np.unique(required):
            columns = required == price
            items = options[group].get(price)
            if not items:
                mass[columns] = 0
                continue
            weights = item_weights[items]
            mass[columns] *= weights.sum() / group_mass
            picks[i, columns] = rng.choice(items, int(columns.sum()), p=weights / weights.sum())
        used |= eligible
    return mass


def exact_features(facts, capacity):
    features = []
    targets = []
    for key, lo, hi in facts:
        if lo != hi:
            continue
        scope, kind = key.split("/")
        mask = catalog_mask(scope)
        if mask is None:
            continue
        if kind in ("单件均价", "每格均价"):
            ratios = set()
            for n in range(1, capacity + 1):
                ticks = round(n * lo / 50)
                if abs(ticks * 50 / n - lo) <= 0.00500001:
                    ratios.add(Fraction(ticks, n))
            if len(ratios) != 1:
                continue
            ratio = ratios.pop()
            units = AREA if kind == "每格均价" else 1
            contribution = (PRICE // 50) * ratio.denominator - units * ratio.numerator
            target = 0
        elif kind in ("总价", "占格", "件数") and int(lo) == lo:
            contribution = {"总价": PRICE, "占格": AREA, "件数": 1}[kind]
            target = int(lo)
        else:
            continue
        features.append(np.asarray(mask * contribution, dtype=np.int64))
        targets.append(target)
    return (
        np.array(features, dtype=np.int64).reshape(-1, len(ITEMS)),
        np.asarray(targets, dtype=np.int64),
    )


def matched_picks(slots, cdfs, features, targets, rng, draws, limit):
    n_targets = len(targets)
    if not n_targets:
        picks = np.empty((len(slots), limit), int)
        for i, group in enumerate(slots):
            ids, cdf = cdfs[group]
            picks[i] = ids[cdf.searchsorted(rng.random(limit))] if len(ids) > 1 else ids[0]
        return picks, np.ones(limit)
    order = rng.permutation(len(slots))
    sides = []
    scores = []
    single_target = n_targets == 1
    feat0 = features[0] if single_target else None
    const_group = {}
    for subset in (order[::2], order[1::2]):
        samples = np.empty((len(subset), draws), int)
        score = np.zeros((n_targets, draws), np.int64)
        constant = np.zeros(n_targets, np.int64)
        score0 = score[0] if single_target else None
        for j, i in enumerate(subset):
            group = slots[i]
            ids, cdf = cdfs[group]
            if len(ids) == 1:
                samples[j].fill(ids[0])
                constant += features[:, ids[0]]
            else:
                s = ids[cdf.searchsorted(rng.random(draws))]
                samples[j] = s
                cg = const_group.get(group)
                if cg is None:
                    f_ids = features[:, ids]
                    if np.all(f_ids == f_ids[:, :1]):
                        cg = f_ids[:, 0]
                    else:
                        cg = False
                    const_group[group] = cg
                if cg is not False:
                    constant += cg
                elif single_target:
                    score0 += feat0[s]
                else:
                    score += features[:, s]
        score += constant[:, None]
        sides.append(samples)
        scores.append(score)
    left, right = scores
    varying = np.any(left != left[:, :1], axis=1) | np.any(right != right[:, :1], axis=1)
    if np.any((left[:, 0] + right[:, 0] != targets) & ~varying):
        return None
    if varying.any():
        def keys(matrix):
            if matrix.shape[0] == 1:
                return matrix[0]
            packed = np.ascontiguousarray(matrix.T)
            return packed.view(np.dtype((np.void, packed.shape[1] * packed.itemsize))).ravel()

        query = keys((targets[:, None] - left)[varying])
        lookup = keys(right[varying])
        order_right = lookup.argsort()
        sorted_keys = lookup[order_right]
        first = np.searchsorted(sorted_keys, query)
        counts = np.searchsorted(sorted_keys, query, side="right") - first
        cumulative = np.cumsum(counts)
        matches = int(cumulative[-1])
        if not matches:
            return None
        offsets = rng.integers(matches, size=limit)
        a = cumulative.searchsorted(offsets, side="right")
        b = order_right[first[a] + offsets - (cumulative[a] - counts[a])]
    else:
        matches = draws ** 2
        a, b = rng.integers(draws, size=(2, limit))
    picks = np.empty((len(slots), limit), int)
    picks[order[::2]] = sides[0][:, a]
    picks[order[1::2]] = sides[1][:, b]
    return picks, np.full(limit, matches / draws ** 2)


class SubtotalSampler:
    """Draw catalog items conditional on the reported prices, including unknown membership."""

    def __init__(self, clues, facts, item_weights, direct=False, enumerated=False, control=None):
        self.control = control
        self.clues = sorted(clues, key=lambda c: c[0].endswith("格"))
        totals = {scope for scope, kind, _ in self.clues if kind == "总价"}
        self.clues = [c for c in self.clues if c[1] == "总价" or c[0] not in totals]
        structural = {
            k.split("/")[0] for k, _, _ in facts if k.split("/")[1] in ("件数", "占格", "隐藏件数")
        }
        if direct:
            known = {k: v for k, v, hi in facts if v == hi}
            targets = []
            for scope in sorted(structural):
                n = known.get(scope + "/件数")
                area = known.get(scope + "/占格")
                if (n is None and area is None) or scope == "全部":
                    continue
                targets.append((scope, "件数占格", (n, area)))
            self.clues = targets + self.clues
            structural = set()
        flags = [
            catalog_mask(scope)
            for scope in sorted(structural)
            if scope != "全部" and catalog_mask(scope) is not None
        ]
        self.signatures = [tuple(bool(flag[i]) for flag in flags) for i in range(len(ITEMS))]
        self.weights = item_weights
        self.dense_limit = 650000 if enumerated else 45000
        self.groups = {}
        self.options = {}
        self.plan = lru_cache(maxsize=16 if enumerated else 96)(self._plan)

    def register(self, pool):
        if pool in self.groups:
            return
        grouped = {}
        for i in pool:
            grouped.setdefault(self.signatures[i], []).append(i)
        self.groups[pool] = {i: tuple(g) for g in grouped.values() for i in g}

    def choices(self, group, scope, kind):
        key = (group, scope, kind)
        if key not in self.options:
            mask = catalog_mask(scope)
            parts = {}
            for i in group:
                if kind in ("计件", "计格", "计件计格"):
                    units = int(mask[i] and kind == "计件计格")
                    amount = int(mask[i]) * (1 if kind == "计件" else int(AREA[i]))
                else:
                    amount = int(PRICE[i] // 50) if mask[i] else 0
                    units = (
                        (int(AREA[i]) if kind == "每格均价" else 1)
                        if (mask[i] and kind != "总价")
                        else 0
                    )
                parts.setdefault((units, amount), []).append(i)
            norm = self.weights[list(group)].sum()
            self.options[key] = tuple(
                (u, p, self.weights[g].sum() / norm, tuple(g)) for (u, p), g in parts.items()
            )
        return self.options[key]

    def _plan(self, scope, kind, groups, units, ticks):
        options = []
        for g in groups:
            options.append([o for o in self.choices(g, scope, kind) if o[0] <= units and o[1] <= ticks])
        if not all(options):
            return None
        minimum = sum(min(o[1] for o in group) for group in options)
        minimum_units = sum(min(o[0] for o in group) for group in options)
        if minimum > ticks or minimum_units > units:
            return None
        ticks -= minimum
        units -= minimum_units
        normalized = []
        stride = 0
        for group in options:
            low = min(o[1] for o in group)
            base_units = min(o[0] for o in group)
            normalized.append(
                [(u - base_units, p - low, w, g) for u, p, w, g in group if u - base_units <= units]
            )
            for u, p, w, g in normalized[-1]:
                stride = gcd(stride, p)
        stride = max(1, stride)
        if ticks % stride:
            return None
        ticks //= stride
        choices = [[(u, p // stride, w, g) for u, p, w, g in group] for group in normalized]
        if (units + 1) * (ticks + 1) * len(groups) > 80000000:
            return None
        if (units + 1) * (ticks + 1) * len(groups) <= self.dense_limit:
            base = np.zeros((units + 1, ticks + 1))
            base[0, 0] = 1.0
            suffix = [base]
            for group in reversed(choices):
                if self.control:
                    self.control.check()
                prev = suffix[-1]
                nxt = np.zeros_like(prev)
                for u, p, w, _ in group:
                    if p <= ticks:
                        nxt[u:, p:] += w * prev[: units + 1 - u, : ticks + 1 - p]
                suffix.append(nxt)
            if not suffix[-1][units, ticks]:
                return None
            return choices, suffix, units, ticks, True
        limit = (1 << (ticks + 1)) - 1
        suffix = [[1] + [0] * units]
        for group in reversed(choices):
            if self.control:
                self.control.check()
            prev = suffix[-1]
            nxt = [0] * (units + 1)
            for u, p, _, _ in group:
                for n in range(u, units + 1):
                    if prev[n - u]:
                        nxt[n] |= (prev[n - u] << p) & limit
            suffix.append(nxt)
        if not ((suffix[-1][units] >> ticks) & 1):
            return None
        return choices, suffix, units, ticks, False

    def draw(self, picks, slots, rng):
        mass = np.ones(picks.shape[1])
        applicable = [self.groups[g] for g in slots]
        for col in range(picks.shape[1]):
            if self.control:
                self.control.check()
            pools = [g[i] for g, i in zip(applicable, picks[:, col])]
            for scope, kind, target in self.clues:
                if kind == "件数占格":
                    count, area = target
                    kind = "计件" if area is None else ("计格" if count is None else "计件计格")
                    n = int(count) if kind == "计件计格" else 0
                    ticks = int(area if area is not None else count)
                    options = [self.choices(g, scope, kind) for g in pools]
                else:
                    options = [self.choices(g, scope, kind) for g in pools]
                    low = sum(min(o[0] for o in group) for group in options)
                    high = sum(max(o[0] for o in group) for group in options)
                    denominators = [
                        n
                        for n in range(low, high + 1)
                        if kind == "总价"
                        or (
                            (n or not target)
                            and abs(50 * round(target * n / 50) - target * n) <= 0.005 * n + 1e-07
                        )
                    ]
                    if not denominators:
                        mass[col] = 0
                        break
                    n = int(rng.choice(denominators))
                    ticks = round(target * (1 if kind == "总价" else n) / 50)
                    if kind == "总价" and ticks * 50 != target:
                        mass[col] = 0
                        break
                    mass[col] *= len(denominators)
                order = []
                for i, opts in enumerate(options):
                    if len(opts) == 1:
                        u, p, _, ids = opts[0]
                        n -= u
                        ticks -= p
                        pools[i] = ids
                    else:
                        order.append(i)
                if min(n, ticks) < 0 or (not order and (n or ticks)):
                    mass[col] = 0
                    break
                if not order:
                    continue
                order.sort(key=lambda i: (len(options[i]), pools[i]))
                plan = self.plan(scope, kind, tuple(pools[i] for i in order), n, ticks)
                if plan is None:
                    mass[col] = 0
                    break
                choices, suffix, units, remaining, dense = plan
                if dense:
                    mass[col] *= suffix[-1][units, remaining]
                for j, (i, choices_at_slot) in enumerate(zip(order, choices)):
                    tail = suffix[len(order) - j - 1]
                    if dense:
                        feasible = [
                            (u, p, w * tail[units - u, remaining - p], ids)
                            for u, p, w, ids in choices_at_slot
                            if u <= units and p <= remaining and tail[units - u, remaining - p] > 0
                        ]
                    else:
                        feasible = [
                            o
                            for o in choices_at_slot
                            if o[0] <= units
                            and o[1] <= remaining
                            and ((tail[units - o[0]] >> (remaining - o[1])) & 1)
                        ]
                    total = sum(o[2] for o in feasible)
                    draw = rng.random() * total
                    for u, p, w, ids in feasible:
                        draw -= w
                        if draw <= 0:
                            break
                    pools[i] = ids
                    units -= u
                    remaining -= p
                    if not dense:
                        mass[col] *= total
            if not mass[col]:
                continue
            for i, g in enumerate(pools):
                if len(g) == 1:
                    picks[i, col] = g[0]
                else:
                    weights = self.weights[list(g)]
                    picks[i, col] = rng.choice(g, p=weights / weights.sum())
        return mass


def board_profiles(edges, area_limits, count, rng, widths=None):
    edges = np.asarray(edges, dtype=int)
    caps = np.full_like(edges, 12) if widths is None else np.asarray(widths, dtype=int)
    if caps.shape != edges.shape or np.any(edges > caps):
        return np.empty((0, len(edges)), int)
    capacity = int(caps.sum())
    lower = max(sum(edges), int(np.ceil(area_limits[0])))
    upper = min(capacity, int(np.floor(area_limits[1])))
    if lower > upper:
        return np.empty((0, len(edges)), int)
    areas = np.arange(max(1, lower), upper + 1)
    if not len(areas):
        return np.empty((0, len(edges)), int)
    excess = np.maximum(0, capacity - areas - DEFAULT_EMPTY_CELLS) / 12
    prior = 1 / (1 + excess ** 2)
    targets = rng.choice(areas, count, p=prior / prior.sum())
    columns = np.arange(12)
    y, x = np.nonzero((columns >= edges[:, None]) & (columns < caps[:, None]))
    profiles = np.tile(edges, (count, 1))
    if len(y):
        row_priority = rng.uniform(0, 3, (count, len(edges))) + np.arange(len(edges))
        slope = rng.uniform(0.04, 0.7, (count, 1))
        order = np.argsort(row_priority[:, y] + slope * (x - edges[y]), axis=1)
        simulations, positions = np.nonzero(np.arange(len(y)) < (targets - edges.sum())[:, None])
        np.add.at(profiles, (simulations, y[order[simulations, positions]]), 1)
    return profiles


def counted_price_trials(
    anchors,
    pools,
    hidden,
    facts,
    rows,
    missing,
    area_limits,
    weights,
    room_counts,
    *,
    domain=None,
    history=(),
    control=None,
    progress=None,
    corners=(),
):
    layouts = counted_layouts(
        anchors, pools, hidden, facts, rows, missing, area_limits, control, domain, history, corners
    )
    if not layouts:
        return None
    shapes = [dict(shape_groups(pool)) for pool in pools] + [dict(shape_groups(hidden))] * missing
    partial = [not a[2] and not (corners and corners[i]) for i, a in enumerate(anchors)] + [False] * missing

    @lru_cache(None)
    def group_mass(group):
        return weights[list(group)].sum()

    log_prior = []
    choices = []
    for layout, multiplicity in layouts.items():
        slots = tuple(groups[shape] for groups, shape in zip(shapes, layout))
        log_prior.append(
            np.log(multiplicity)
            + sum(
                np.log(group_mass(group) / (w * h if anchor else 1))
                for group, (w, h), anchor in zip(slots, layout, partial)
            )
        )
        choices.append(slots)
    prior = np.exp(np.asarray(log_prior) - max(log_prior))
    prior /= prior.sum()
    rng = np.random.default_rng(43997)
    prices = [
        (*key.split("/"), lo)
        for key, lo, hi in facts
        if lo == hi and key.split("/")[1] in ("总价", "单件均价", "每格均价")
    ]
    solver = SubtotalSampler(prices, facts, weights, direct=True, enumerated=True, control=control)
    v = []
    m = []
    batch = 16 if control else 512
    for _ in range(1536 // batch):
        if control:
            control.check()
        for j, count in enumerate(rng.multinomial(batch, prior)):
            if not count:
                continue
            slots = choices[j]
            for g in slots:
                solver.register(g)
            picks = np.empty((len(slots), count), int)
            for i, g in enumerate(slots):
                picks[i] = g[0]
            mass = solver.draw(picks, slots, rng)
            valid = (mass > 0) & compatible_trials(picks, facts, len(anchors))
            for grade, (lo, hi) in zip((3, 4), room_counts):
                n = (GRADE[picks] == grade).sum(axis=0)
                valid &= (n >= lo) & (n <= hi)
            if not valid.any():
                continue
            v.extend(PRICE[picks[:, valid]].sum(axis=0))
            m.extend(mass[valid])
        if progress and m:
            progress(np.asarray(v), np.asarray(m))
        if len(m) >= 64 and sum(m) ** 2 >= 32 * np.dot(m, m):
            break
    if not m:
        return None
    return np.asarray(v), np.asarray(m)


def partial_trials(
    anchors,
    pools,
    hidden_pool,
    facts,
    profiles,
    item_weights,
    room_counts,
    *,
    conditional=False,
    seed=43081,
    board_only=False,
    subtotals=False,
    control=None,
    on_first=None,
    adjust_red=False,
    domain=None,
    history=(),
    corners=(),
    budgets=None,
    category_counts=False,
):
    rng = np.random.default_rng(seed)
    geometry = Random(seed)
    rows = profiles.shape[1]
    fixed = 0
    edges = [0] * rows
    unknown = []
    for i, (x, y, w, h) in enumerate(anchors):
        x -= 1
        y -= 1
        if min(x, y) < 0 or x + (w or 1) > 12 or y + (h or 1) > rows:
            return None
        block = rectangle(x, y, w or 1, h or 1)
        if fixed & block:
            return None
        fixed |= block
        for j in range(y, y + (h or 1)):
            edges[j] = max(edges[j], x + (w or 1))
        if not w:
            unknown.append(i)
    groups = {
        pool: [(w, h, group, item_weights[list(group)].sum()) for (w, h), group in shape_groups(pool)]
        for pool in set(pools) | {hidden_pool}
    }
    placements = {}
    for i in unknown:
        x, y = anchors[i][:2]
        anchor = rectangle(x - 1, y - 1, 1, 1)
        options = []
        for w, h, group, mass in groups[pools[i]]:
            for left in anchor_starts(x, w, 12, corners and corners[i]):
                for top in anchor_starts(y, h, rows, corners and corners[i]):
                    mask = rectangle(left, top, w, h) ^ anchor
                    if mask & fixed:
                        continue
                    options.append((mask, group, mass if (corners and corners[i]) else mass / (w * h)))
        if not options:
            return None
        placements[i] = options
    unknown.sort(key=lambda i: len(placements[i]))
    ranges = {k: (lo, hi) for k, lo, hi in facts}
    area_min, area_max = ranges.get("全部/占格", (0, 12 * rows))
    n_min, n_max = ranges.get("全部/件数", (1, 12 * rows))
    totals = []
    batches = []
    masses = []
    red_counts = []
    high_value_counts = []
    draw_cache = {}
    clues = [
        (*key.split("/"), lo)
        for key, lo, hi in facts
        if lo == hi and key.split("/")[1] in ("总价", "单件均价", "每格均价")
    ]
    options = {}
    if clues:
        for entries in groups.values():
            for _, _, group, _ in entries:
                if group in options:
                    continue
                prices = {}
                for i in group:
                    prices.setdefault(PRICE[i], []).append(i)
                options[group] = prices
    per_layout = 32
    if conditional:
        direct = subtotals == 2
        solver = (
            SubtotalSampler(clues, facts, item_weights, direct, control=control)
            if (subtotals and clues)
            else None
        )
        structural = (
            ()
            if (direct and solver)
            else (
                tuple(f for f in facts if f[0].split("/")[1] not in ("总价", "单件均价", "每格均价"))
                if solver
                else facts
            )
        )
        if direct and solver:
            per_layout = 8
        features, targets = exact_features(structural, 12 * rows)
        cdfs = {}
        for entries in groups.values():
            for _, _, group, _ in entries:
                if group not in cdfs:
                    if solver:
                        solver.register(group)
                    ids = np.asarray(group)
                    cdf = np.cumsum(item_weights[ids])
                    cdfs[group] = (ids, cdf / cdf[-1])

    hidden_group_entries = groups[hidden_pool]
    hidden_by_cell = tuple(
        tuple(
            (rectangle(pos % 12, pos // 12, w, h), group, mass)
            for w, h, group, mass in hidden_group_entries
            if (pos % 12) + w <= 12 and (pos // 12) + h <= rows
        )
        for pos in range(12 * rows)
    )

    @lru_cache(maxsize=8192)
    def hidden_fits(free):
        return [
            entry
            for entry in hidden_by_cell[(free & -free).bit_length() - 1]
            if (entry[0] & free) == entry[0]
        ]

    can_fill_singles = any(w == h == 1 for w, h, _, _ in groups[hidden_pool])
    largest = max((w * h for w, h, _, _ in groups[hidden_pool]), default=0)
    peak = (
        next(
            (
                (key.split("/")[1], lo, hi)
                for key, lo, hi in facts
                if key in ("全部/最高品质单件占格", "全部/最高品质单价")
            ),
            None,
        )
        if board_only
        else None
    )
    if peak:
        field = AREA if peak[0] == "最高品质单件占格" else PRICE
        target_items = (field >= peak[1]) & (field <= peak[2])
        min_grade = max((min(GRADE[list(g)]) for g in pools), default=0)
        min_grade = max(min_grade, int(ranges.get("全部/最高品质", (0, 4))[0]))
        max_grade = int(ranges.get("全部/最高品质", (0, 4))[1])
        witness = target_items & (GRADE >= min_grade) & (GRADE <= max_grade)
        shapes = {(ITEMS[i]["w"], ITEMS[i]["h"]) for i in hidden_pool if witness[i]}
        locations = tuple(
            rectangle(x, y, w, h)
            for w, h in shapes
            for y in range(rows - h + 1)
            for x in range(13 - w)
        )

        @lru_cache(maxsize=8192)
        def witness_space(free):
            return any((free & mask) == mask for mask in locations)

        @lru_cache(maxsize=4096)
        def can_witness(group):
            return any(witness[i] for i in group)

        @lru_cache(maxsize=4096)
        def peak_groups(group, rank):
            choices = tuple(i for i in group if GRADE[i] <= rank)
            yes = tuple(i for i in choices if witness[i] and GRADE[i] == rank)
            no = tuple(i for i in choices if i not in yes)
            total = item_weights[list(group)].sum()
            keep = item_weights[list(choices)].sum() if choices else 0.0
            prob = item_weights[list(yes)].sum() / keep if yes else 0.0
            return choices, yes, no, keep / total, prob

    @lru_cache(maxsize=32768)
    def completion_mass(free, low, high):
        area = free.bit_count()
        if not free:
            return float(low <= 0 <= high)
        if high <= 0 or low > area or area > high * largest:
            return 0.0
        fits = hidden_fits(free)
        if not fits:
            return 0.0
        if low <= 1 and high >= area and any(mask.bit_count() == 1 for mask, _, _ in fits):
            return 1.0
        if control and completion_mass.cache_info().misses % 128 == 0:
            control.check()
        if completion_mass.cache_info().misses > 18000:
            raise OverflowError
        return (
            sum(m * completion_mass(free ^ mask, max(0, low - 1), high - 1) for mask, _, m in fits)
            / sum(p[2] for p in fits)
        )

    def draw(group):
        if len(group) == 1:
            return group[0]
        if group not in draw_cache:
            weight = item_weights[list(group)]
            draw_cache[group] = np.cumsum(weight / weight.sum())
            draw_cache[group][-1] = 1
        return np.asarray(group)[np.searchsorted(draw_cache[group], rng.random(per_layout))]

    floors, caps = domain or (edges, (12,) * rows)
    minimum = np.maximum(floors, edges)
    if np.any(minimum > caps):
        return None
    pockets = (
        outline_pockets(
            anchors, pools, hidden_pool, tuple(floors), tuple(caps), tuple(item_weights), corners
        )
        if board_only
        else ()
    )
    joint_slots = {slot for pocket in pockets for slot in pocket.slots}
    unknown = [slot for slot in unknown if slot not in joint_slots]
    for batch, profile in enumerate(profiles):
        if control:
            control.check()
        layout_mass = 1.0
        widths = np.clip(profile, minimum, caps).astype(int).tolist()
        target = int(np.clip(sum(widths), area_min, area_max))
        while sum(widths) != target:
            grow = sum(widths) < target
            choices = [i for i, w in enumerate(widths) if (w < caps[i] if grow else w > minimum[i])]
            if not choices:
                break
            widths[geometry.choice(choices)] += 1 if grow else -1
        if sum(widths) != target:
            continue
        board = row_mask(widths)
        layout_mass *= bottom_empty_weight(board, history)
        free = board ^ fixed
        slots = list(pools)
        for pocket in pockets:
            free &= ~pocket.cells
            for slot, group in pocket.draw(geometry):
                if slot is None:
                    slots.append(group)
                else:
                    slots[slot] = group
        for i in unknown:
            fits = [p for p in placements[i] if (p[0] & free) == p[0]]
            if not fits:
                break
            mask, slots[i], _ = geometry.choices(fits, weights=[p[2] for p in fits])[0]
            free ^= mask
        else:
            need_peak = bool(peak) and not any(can_witness(g) for g in slots)
            if need_peak and not witness_space(free):
                continue
            batch_lo, batch_hi = n_min, n_max
            if board_only and room_counts:
                certain_n = [0] * 5
                certain_a = [0] * 5
                for group in slots:
                    g = GRADE[group[0]]
                    if all(GRADE[i] == g for i in group):
                        certain_n[g] += 1
                        certain_a[g] += AREA[group[0]]
                count_bounds = []
                area_bounds = []
                for g, grade in enumerate(GRADES):
                    lo, hi = ranges.get(grade + "/件数", (0, target))
                    if g >= 3:
                        room_lo, room_hi = room_counts[g - 3]
                        lo, hi = max(lo, room_lo), min(hi, room_hi)
                    amin, amax = ranges.get(grade + "/占格", (0, target))
                    count_bounds.append((max(certain_n[g], lo), hi))
                    area_bounds.append((max(certain_a[g], amin), amax))
                area_floor = sum(a for a, _ in area_bounds)
                if area_floor > target:
                    continue
                grade_caps = [
                    min(
                        hi,
                        min(area_bounds[g][1], target - area_floor + area_bounds[g][0])
                        - certain_a[g]
                        + certain_n[g],
                    )
                    for g, (_, hi) in enumerate(count_bounds)
                ]
                if any(lo > hi for (lo, _), hi in zip(count_bounds, grade_caps)):
                    continue
                batch_lo = max(batch_lo, sum(lo for lo, _ in count_bounds))
                batch_hi = min(batch_hi, sum(grade_caps))
            guide = (
                conditional
                and bool(free)
                and (
                    batch_hi == batch_lo
                    or (
                        board_only
                        and (batch_hi < len(slots) + free.bit_count() or batch_lo > len(slots) + 1)
                    )
                )
            )
            if guide:
                try:
                    layout_mass *= completion_mass(
                        free, max(0, int(batch_lo) - len(slots)), int(batch_hi) - len(slots)
                    )
                except OverflowError:
                    guide = False
                if not layout_mass:
                    continue
            while free and len(slots) < batch_hi:
                fits = hidden_fits(free)
                if can_fill_singles and len(slots) + free.bit_count() <= batch_hi and len(slots) + 1 >= batch_lo:
                    guide = False
                if guide:
                    low = max(0, int(batch_lo) - len(slots) - 1)
                    high = int(batch_hi) - len(slots) - 1
                    fits = [(mask, g, m * completion_mass(free ^ mask, low, high)) for mask, g, m in fits]
                if not fits:
                    break
                probabilities = [p[2] for p in fits]
                if need_peak:
                    kept = [p for p in fits if can_witness(p[1]) or witness_space(free ^ p[0])]
                    if not kept:
                        break
                    layout_mass *= sum(p[2] for p in kept) / sum(probabilities)
                    fits = kept
                    probabilities = [p[2] for p in fits]
                if not sum(probabilities):
                    break
                if board_only and not guide and batch_hi < len(slots) + free.bit_count():
                    slots_left = batch_hi - len(slots)
                    desired = free.bit_count() / max(1, slots_left)
                    biased = [
                        w * min(6.0, max(0.2, mask.bit_count() / desired)) ** min(2.0, desired)
                        for mask, _, w in fits
                    ]
                    chosen = geometry.choices(range(len(fits)), weights=biased)[0]
                    layout_mass *= probabilities[chosen] * sum(biased) / (biased[chosen] * sum(probabilities))
                    mask, group, _ = fits[chosen]
                else:
                    mask, group, _ = geometry.choices(fits, weights=probabilities)[0]
                if need_peak and can_witness(group):
                    need_peak = False
                slots.append(group)
                free ^= mask
            if free or not (batch_lo <= len(slots) <= batch_hi):
                continue
            if peak and conditional:
                branches = []
                for rank in range(min_grade, max_grade + 1):
                    parts = [peak_groups(group, rank) for group in slots]
                    remaining = 1.0
                    first = []
                    for _, _, _, _, p in parts:
                        first.append(remaining * p)
                        remaining *= 1 - p
                    chance = np.prod([part[3] for part in parts]) * sum(first)
                    if chance > 0:
                        branches.append((parts, first, chance))
                if not branches:
                    continue
                odds = [b[2] for b in branches]
                parts, first, _ = geometry.choices(branches, weights=odds)[0]
                selected = geometry.choices(range(len(slots)), weights=first)[0]
                layout_mass *= sum(odds)
                slots = [
                    p[2] if i < selected else (p[1] if i == selected else p[0])
                    for i, p in enumerate(parts)
                ]
                for group in slots:
                    if group not in cdfs:
                        ids = np.asarray(group)
                        cdf = np.cumsum(item_weights[ids])
                        cdfs[group] = (ids, cdf / cdf[-1])
                        if solver:
                            solver.register(group)
            if conditional:
                pair = matched_picks(slots, cdfs, features, targets, rng, 1024, per_layout)
                if pair is None:
                    continue
                picks, mass = pair
                if solver:
                    mass *= solver.draw(picks, slots, rng)
                mass *= layout_mass / per_layout
            else:
                picks = np.empty((len(slots), per_layout), int)
                for i, group in enumerate(slots):
                    picks[i] = draw(group)
                mass = condition_prices(picks, slots, clues, options, item_weights, rng)
            valid = (mass > 0) & compatible_trials(picks, facts, len(pools))
            for g, (lo, hi) in zip((3, 4), room_counts):
                n = (GRADE[picks] == g).sum(axis=0)
                valid &= (n >= lo) & (n <= hi)
            prices = PRICE[picks].sum(axis=0)
            if budgets is not None:
                low, high = budgets[batch]
                valid &= (prices >= low) & (prices <= high)
            if not valid.any():
                continue
            if adjust_red:
                reds = (GRADE[picks[:, valid]] == 4).sum(axis=0)
                red_counts.extend(reds)
                mass[valid] *= red_count_weight(reds)
            if category_counts:
                high_value_counts.extend(HIGH_VALUE_CATEGORY_GOLD_RED[picks[:, valid]].sum(axis=0))
            totals.extend(prices[valid])
            batches.extend([batch] * int(valid.sum()))
            masses.extend(mass[valid])
            if on_first is not None:
                on_first(np.asarray(totals), np.asarray(masses))
                on_first = None
    if not totals:
        return None
    trials = (np.asarray(totals), np.asarray(batches), np.asarray(masses))
    if adjust_red:
        trials = (*trials, np.asarray(red_counts))
    if category_counts:
        return (*trials, np.asarray(high_value_counts))
    return trials
