"""Fit footprints and clue-equivalent groups, then average unresolved catalog prices."""

from collections import defaultdict
from time import monotonic
import highspy
import numpy as np

from .calculator_trials import (
    AREA,
    GRADE,
    PRICE,
    HIGH_VALUE_CATEGORY_GOLD_RED,
    catalog_mask,
    compatible_trials,
    rectangle,
    outside_cells,
)
from .calculator_space import ITEMS, anchor_starts, bottom_empty_weight, row_mask
from .calculator_rooms import red_count_weight


class BoardInfeasible(Exception):
    """The observed footprint and clue constraints have no common layout."""


def grouped_price_draws(
    anchors,
    pools,
    hidden,
    rows,
    facts,
    weights,
    target_area,
    deadline,
    rng,
    domain=None,
    history=(),
    corners=(),
    budget=None,
    budget_target=None,
    category_counts=False,
):
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads", 1)
    model.setOptionValue("mip_rel_gap", 0.1)
    inf = highspy.kHighsInf

    def variable(upper, integer=True, cost=0.0):
        col = model.getNumCol()
        model.addCol(cost, 0.0, upper, 0, [], [])
        if integer:
            model.changeColIntegrality(col, highspy.HighsVarType.kInteger)
        return col

    def row(low, high, cols, coeff=None):
        model.addRow(low, high, len(cols), cols, np.ones(len(cols)) if coeff is None else coeff)

    def prefer(cols, coefficients, target, cost):
        plus, minus = variable(inf, False, cost), variable(inf, False, cost)
        row(target, target, [*cols, plus, minus], [*coefficients, 1.0, -1.0])

    measures = []
    features = []
    for key, low, high in facts:
        scope, kind = key.split("/")
        mask = catalog_mask(scope)
        if mask is None:
            return None
        measures.append((mask, kind, low, high))
        features.append(mask)
        if kind in ("总价", "每格均价", "单件均价"):
            features.append(np.where(mask, PRICE, 0))
        if kind in ("最高品质", "最高品质单价", "最高品质单件占格"):
            features.append(np.where(mask, GRADE, -1))
        if kind in ("最高品质单价", "占格最多单价"):
            features.append(mask & (PRICE >= low) & (PRICE <= high))
    signatures = list(zip(*features)) if features else [()] * len(ITEMS)
    floors, widths = domain or ((0,) * rows, ())
    outside = outside_cells(widths)
    fixed = 0
    for x, y, w, h in anchors:
        w, h = w or 1, h or 1
        if not (1 <= x <= 13 - w and 1 <= y <= rows + 1 - h):
            return None
        block = rectangle(x - 1, y - 1, w, h)
        if (fixed | outside) & block:
            return None
        fixed |= block
    cells = [[] for _ in range(12 * rows)]
    counts, examples, members, visible = [], [], [], []
    for slot, pool in enumerate((*pools, hidden)):
        seen = slot < len(pools)
        by_shape = defaultdict(lambda: defaultdict(list))
        for i in pool:
            item = ITEMS[i]
            by_shape[(item["w"], item["h"])][signatures[i]].append(i)
        slot_cols = []
        prior_mass = []
        for (w, h), classes in by_shape.items():
            if seen:
                x, y, known_w, known_h = anchors[slot]
                anchor = rectangle(x - 1, y - 1, known_w or 1, known_h or 1)
                blocked = fixed ^ anchor
                lefts = anchor_starts(x, w, 12, corners and corners[slot])
                tops = anchor_starts(y, h, rows, corners and corners[slot])
                if known_w:
                    if (known_w, known_h) != (w, h):
                        continue
                    lefts, tops = (x - 1,), (y - 1,)
            else:
                blocked = fixed
                lefts, tops = range(13 - w), range(rows + 1 - h)
            blocks = [rectangle(left, top, w, h) for top in tops for left in lefts]
            blocks = [block for block in blocks if not (block & (blocked | outside))]
            if not blocks:
                continue
            shape_cols = []
            for ids in classes.values():
                mass = weights[ids]
                if mass.sum() <= 0:
                    continue
                col = variable(1 if seen else min(len(blocks), 12 * rows // (w * h)))
                shape_cols.append(col)
                counts.append(col)
                slot_cols.append(col)
                examples.append(ids[0])
                members.append(ids)
                visible.append(seen)
                prior_mass.append(float(mass.sum()))
            if not shape_cols:
                continue
            locations = []
            for block in blocks:
                col = variable(1)
                locations.append(col)
                bits = block
                while bits:
                    bit = bits & -bits
                    cells[bit.bit_length() - 1].append(col)
                    bits ^= bit
            row(0, 0, locations + shape_cols, [1] * len(locations) + [-1] * len(shape_cols))
        if seen:
            row(1, 1, slot_cols)
        if len(slot_cols) > 1:
            fractions = np.asarray(prior_mass) / sum(prior_mass)
            if seen:
                for col, fraction in zip(slot_cols, fractions):
                    model.changeColCost(col, float(-np.log(fraction) - rng.gumbel()) * 0.05)
            else:
                total = variable(12 * rows, False)
                row(0, 0, [total, *slot_cols], [-1, *([1] * len(slot_cols))])
                for col, fraction in zip(slot_cols, fractions):
                    prefer([col, total], [1.0, -fraction], 0.0, 0.2)
    if not counts:
        raise BoardInfeasible
    occupied = []
    for i, columns in enumerate(cells):
        bit = variable(1, False)
        occupied.append(bit)
        if i % 12 < floors[i // 12]:
            model.changeColBounds(bit, 1, 1)
        row(0, 0, [bit, *columns], [-1, *([1] * len(columns))])
        if i % 12:
            row(0, 1, [occupied[i - 1], bit], [1, -1])
    prefer(occupied, np.ones(len(cells)), target_area, 1.0)
    row(1, 12 * rows, counts)
    ids = np.asarray(examples)
    cols = np.asarray(counts, dtype=np.int32)
    for mask, kind, low, high in measures:
        active = mask[ids]
        if kind == "隐藏件数":
            active = active & ~np.asarray(visible)
        c, a, p, g = cols[active], AREA[ids[active]], PRICE[ids[active]], GRADE[ids[active]]
        if kind in ("件数", "隐藏件数", "占格", "轮廓占格", "总价"):
            coeff = p if kind == "总价" else (a if kind in ("占格", "轮廓占格") else None)
            row(low, high, c, coeff)
        elif kind in ("单件均价", "每格均价"):
            if high == 0:
                row(0, 0, c)
                continue
            units = a if kind == "每格均价" else 1
            row(1, inf, c)
            pad = 0.005 if low == high else 0.0
            row(0, inf, c, p - (low - pad) * units)
            row(-inf, 0, c, p - (high + pad) * units)
        elif kind == "最高品质":
            row(0, 0, c[g > high])
            row(1, inf, c[g >= low])
        elif kind in ("最高品质单价", "最高品质单件占格", "占格最多单价"):
            rank = a if kind == "占格最多单价" else g
            field = a if kind == "最高品质单件占格" else p
            selectors = []
            for r in np.unique(rank[(field >= low) & (field <= high)]):
                match = c[(rank == r) & (field >= low) & (field <= high)]
                higher = c[rank > r]
                selector = variable(1)
                selectors.append(selector)
                row(0, inf, [*match, selector], [*np.ones(len(match)), -1])
                row(0, 12 * rows, [*higher, selector], [*np.ones(len(higher)), 12 * rows])
            row(1, 1, selectors)
        else:
            return None
    if budget:
        low, high = budget
        row(-inf, high, cols, [int(PRICE[pool].min()) for pool in members])
        row(low, inf, cols, [int(PRICE[pool].max()) for pool in members])
    if budget_target is not None:
        means = [np.average(PRICE[pool], weights=weights[pool]) / 1000000.0 for pool in members]
        prefer(cols, means, budget_target / 1000000.0, 0.4)
    remaining = deadline - monotonic()
    if remaining <= 0:
        return None
    model.setOptionValue("time_limit", remaining)
    model.run()
    if model.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
        if budget:
            return None
        raise BoardInfeasible
    solution = model.getSolution()
    if (
        not solution.value_valid
        or model.getInfo().primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible
    ):
        return None
    values = np.asarray(solution.col_value)
    n = np.rint(values[cols]).astype(int)
    picks = np.repeat(ids, n)[:, None]
    if not len(picks) or not compatible_trials(picks, facts, len(anchors))[0]:
        return None
    totals = np.zeros(256, dtype=np.int64)
    reds = np.zeros(len(totals), dtype=int)
    high_value_counts = np.zeros(len(totals), dtype=int)
    for j in np.flatnonzero(n):
        pool = members[j]
        prices = PRICE[pool]
        if len(pool) == 1:
            totals += n[j] * prices[0]
            reds += n[j] * int(GRADE[pool[0]] == 4)
            if category_counts:
                high_value_counts += n[j] * int(HIGH_VALUE_CATEGORY_GOLD_RED[pool[0]])
            continue
        mass = weights[pool]
        draw = rng.choice(pool, (n[j], len(totals)), p=mass / mass.sum())
        totals += PRICE[draw].sum(axis=0)
        reds += (GRADE[draw] == 4).sum(axis=0)
        if category_counts:
            high_value_counts += HIGH_VALUE_CATEGORY_GOLD_RED[draw].sum(axis=0)
    widths = np.rint(values[occupied]).astype(int).reshape(rows, 12).sum(axis=1)
    mass = red_count_weight(reds) * bottom_empty_weight(row_mask(widths), history)
    if budget:
        valid = (totals >= low) & (totals <= high)
        if not valid.any():
            return None
        totals, mass, reds = totals[valid], mass[valid], reds[valid]
        if category_counts:
            high_value_counts = high_value_counts[valid]
    result = (tuple(n), totals, mass, reds)
    if category_counts:
        return (*result, high_value_counts)
    return result
