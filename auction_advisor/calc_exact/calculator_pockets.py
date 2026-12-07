"""Table-weighted rectangle covers of small occupied regions enclosed by visible outlines."""

from collections import defaultdict
from functools import lru_cache

from .calculator_space import ITEMS, row_mask


def block(x, y, w, h):
    return sum(((1 << w) - 1) << (12 * j + x) for j in range(y, y + h))


class Pocket:
    def __init__(self, cells, slots, choices):
        self.cells = cells
        self.slots = slots
        self.choices = choices
        visits = {cells: 1.0}
        self.shapes = defaultdict(lambda: defaultdict(float))
        for mask in sorted(choices, key=int.bit_count, reverse=True):
            for rest, slot, shape, _, probability in choices[mask]:
                mass = visits.get(mask, 0.0) * probability
                visits[rest] = visits.get(rest, 0.0) + mass
                if slot is not None:
                    self.shapes[slot][shape] += mass

    def draw(self, rng):
        mask = self.cells
        while mask:
            options = self.choices[mask]
            rest, slot, _, ids, _ = rng.choices(options, weights=[p[-1] for p in options])[0]
            yield (slot, ids)
            mask = rest

    def anchored_cover(self):
        @lru_cache(maxsize=None)
        def search(mask):
            if not mask:
                return 1.0, {}
            best, cover = 0.0, None
            for rest, slot, shape, _, probability in self.choices[mask]:
                if slot is None:
                    continue
                weight, suffix = search(rest)
                if probability * weight > best:
                    best, cover = probability * weight, {slot: shape, **suffix}
            return best, cover

        return search(self.cells)[1]


@lru_cache(maxsize=48)
def outline_pockets(anchors, pools, hidden, floors, widths, weights, corners=()):
    rows = len(widths)
    domain = row_mask(widths)
    occupied = row_mask(floors)
    fixed = 0
    marks = {}
    for slot, (x, y, w, h) in enumerate(anchors):
        if w and h:
            fixed |= block(x - 1, y - 1, w, h)
        elif 1 <= x <= 12 and 1 <= y <= rows:
            marks[1 << ((y - 1) * 12 + x - 1)] = slot
    dark = domain & ~fixed
    result = []
    left_edge = row_mask((1,) * rows)
    right_edge = left_edge << 11

    @lru_cache(maxsize=None)
    def shape_options(ids):
        by_shape = defaultdict(list)
        for i in ids:
            by_shape[ITEMS[i]["w"], ITEMS[i]["h"]].append(i)
        total = sum(weights[i] for i in ids)
        return [
            (shape, tuple(group), sum(weights[i] for i in group) / total)
            for shape, group in by_shape.items()
            if total > 0
        ]

    while dark:
        component = dark & -dark
        while True:
            near = (
                ((component & ~left_edge) >> 1)
                | ((component & ~right_edge) << 1)
                | (component >> 12)
                | (component << 12)
            )
            expanded = component | (near & dark)
            if expanded == component:
                break
            component = expanded
        dark ^= component
        local = {bit: i for bit, i in marks.items() if bit & component}
        if (
            (component & ~occupied)
            or component.bit_count() > 36
            or (not local and component.bit_count() != 1)
        ):
            continue
        mask_marks = sum(local)
        outside = occupied & ~component
        unmarked = outside & ~(fixed | sum(marks))
        unseen_rate = (unmarked.bit_count() + 1) / (outside.bit_count() + 2)
        placements = defaultdict(list)
        for slot in (*local.values(), None):
            for (w, h), ids, probability in shape_options(hidden if slot is None else pools[slot]):
                for y in range(rows - h + 1):
                    for x in range(13 - w):
                        bit = 1 << (12 * y + x)
                        if not (bit & component):
                            continue
                        rect = block(x, y, w, h)
                        marked = rect & mask_marks
                        if (
                            (rect & ~component)
                            or local.get(marked) != slot
                            or (slot is None and marked)
                        ):
                            continue
                        if slot is not None and corners and corners[slot] and bit != marked:
                            continue
                        weight = probability * unseen_rate if slot is None else probability
                        placements[bit].append((rect, slot, (w, h), ids, weight))
        choices = {}
        memo = {0: 1.0}

        def partition(mask):
            if mask in memo:
                return memo[mask]
            if len(memo) >= 4096:
                raise OverflowError
            options = []
            for rect, slot, shape, ids, prior in placements[mask & -mask]:
                if rect & ~mask:
                    continue
                rest = mask ^ rect
                mass = prior * partition(rest)
                if not mass:
                    continue
                options.append((rest, slot, shape, ids, mass))
            total = sum(row[-1] for row in options)
            if total:
                choices[mask] = [(*row[:-1], row[-1] / total) for row in options]
            memo[mask] = total
            return total

        try:
            if partition(component):
                result.append(Pocket(component, tuple(local.values()), choices))
        except OverflowError:
            continue
    return tuple(result)
