"""Describe only cells/attributes actually revealed by the board."""

from collections import namedtuple
from functools import lru_cache
import json

import numpy as np

from . import DATA_DIR
from .clue_rules import CATEGORIES, GRADES

ITEMS = json.loads((DATA_DIR / "auction-data-3.4.json").read_bytes())["items"]
SHAPES = tuple(sorted({(a["w"], a["h"]) for a in ITEMS}))
Layout = namedtuple(
    "Layout",
    "used free_caps features right_edges outer_edges dark_tail turn free_grades closed_suffix draws covered_count anchors candidate_footprint bottom_history",
    defaults=(0, 0, (), -1, 0, None, (), (), ()),
)
DEFAULT_EMPTY_CELLS = 36


def anchor_starts(pos, size, limit, corner):
    if corner:
        return (pos - 1,) if 1 <= pos <= limit - size + 1 else ()
    return range(max(0, pos - size), min(pos, limit - size + 1))


def row_mask(widths):
    return sum(((1 << int(w)) - 1) << (12 * y) for y, w in enumerate(widths))


def bottom_empty_weight(occupied, history):
    repeats = sum(n for bit, n in history if occupied & (1 << bit))
    return 2.0 ** (-repeats / 12)


def outer_edges(right_edges):
    hull = []
    for y, x in enumerate(right_edges):
        if not x:
            continue
        while len(hull) >= 2:
            a, b = hull[-2]
            c, d = hull[-1]
            if (d - b) * (y - c) > (x - d) * (c - a):
                break
            hull.pop()
        hull.append((y, x))
    result = list(right_edges)
    for (a, b), (c, d) in zip(hull, hull[1:]):
        for y in range(a + 1, c):
            result[y] = b + ((d - b) * (y - a) + c - a - 1) // (c - a)
    return tuple(result)


@lru_cache(maxsize=2048)
def candidate_indices(w, h, q, cat, item_id, excluded=()):
    return tuple(
        i
        for i, a in enumerate(ITEMS)
        if (not w or (a["w"], a["h"]) == (w, h))
        and (not q or a["q"] == q)
        and (not cat or a["cat"] == cat)
        and a["cat"] not in excluded
        and (not item_id or a["id"] == item_id)
    )


@lru_cache(maxsize=2048)
def visible_price(w, h, q, cat, item_id, excluded=()):
    pool = [ITEMS[i]["price"] for i in candidate_indices(w, h, q, cat, item_id, excluded)]
    return float(np.median(pool)) if pool else 0.0


def weighted_item_value(indices, weights):
    if not indices:
        return 0.0
    return sum(ITEMS[i]["price"] * weights[i] for i in indices) / sum(weights[i] for i in indices)


def miyabi_outlines(marks):
    result = []
    for m in marks:
        if not m.get("q") and m.get("confirmed_ungraded") and (m.get("w") or m.get("confirmed_dashed")):
            options = [
                ITEMS[i]
                for i in candidate_indices(
                    m.get("w") or 0,
                    m.get("h") or 0,
                    "",
                    m.get("cat", ""),
                    m.get("id", 0),
                    tuple(m.get("excluded_cats", ())),
                )
                if ITEMS[i]["q"] in ("S", "Z")
                and (not m.get("possible_ids") or ITEMS[i]["id"] in m["possible_ids"])
            ]
            if options:
                m = dict(m, high_only=True, possible_ids=tuple(i["id"] for i in options))
                if len({i["q"] for i in options}) == 1:
                    m.update(q=options[0]["q"], catalog_grade=True)
        result.append(m)
    return result


def unseen_piece_minimum(cells, marks, rows, allowed_grades):
    cells = set(cells)
    solid = set()
    anchors = {}
    for m in marks:
        x, y = m["x"], m["y"]
        if m.get("w") and not m.get("dashed"):
            solid.update((i, j) for i in range(x, x + m["w"]) for j in range(y, y + m["h"]))
        else:
            anchors[x, y] = m
    if not cells:
        return 0
    shapes = {(i["w"], i["h"]) for i in ITEMS if i["q"] in allowed_grades}
    placements = []
    for w, h in shapes:
        for x in range(1, 14 - w):
            for y in range(1, rows + 2 - h):
                rect = {(i, j) for i in range(x, x + w) for j in range(y, y + h)}
                hits = rect & cells
                if not hits or (rect & solid):
                    continue
                owners = rect & anchors.keys()
                if len(owners) > 1:
                    continue
                if owners:
                    m = anchors[next(iter(owners))]
                    if any(
                        candidate_indices(w, h, g, m.get("cat", ""), m.get("id", 0))
                        for g in allowed_grades
                        if not m.get("q") or g == m["q"]
                    ) and (not m.get("q") or (x, y) == (m["x"], m["y"])):
                        placements.append((hits, True))
                else:
                    placements.append((hits, False))
    for hits, existing in placements:
        if existing:
            cells -= hits
    if not cells:
        return 0
    bits = {p: 1 << i for i, p in enumerate(sorted(cells))}
    choices = {
        sum(bits[p] for p in hits & cells)
        for hits, existing in placements
        if not existing and (hits & cells)
    }
    if not choices:
        return 1

    @lru_cache(None)
    def cover(mask):
        if not mask:
            return 0
        first = mask & -mask
        return 1 + min((cover(mask & ~m) for m in choices if m & first), default=0)

    components = []
    for mask in choices:
        separate = []
        for component in components:
            if mask & component:
                mask |= component
            else:
                separate.append(component)
        components = [*separate, mask]

    minimum = 0
    for component in components:
        size = component.bit_count()
        largest = max(m.bit_count() for m in choices if m & component)
        minimum += cover(component) if size <= 16 else (size + largest - 1) // largest
    return minimum


def miyabi_gaps(marks, rows, dark, allowed_grades=("S", "Z"), stats=(), covered_count=None):
    if not rows:
        return [], []
    solid = set()
    seen = set()
    valuable = set()
    edges = [0] * rows
    for m in marks:
        w, h = m.get("w") or 1, m.get("h") or 1
        cells = {
            (x, y)
            for x in range(m["x"], m["x"] + w)
            for y in range(m["y"], m["y"] + h)
            if 1 <= y <= rows
        }
        seen.update(cells)
        if m.get("q") in ("S", "Z") or m.get("high_only"):
            valuable.update(cells)
        if m.get("w") and not m.get("dashed"):
            solid.update(cells)
            for x, y in cells:
                edges[y - 1] = max(edges[y - 1], x)
    rest = {
        (x, y)
        for x, y in dark - seen
        if 1 <= y <= rows and 1 <= x <= edges[y - 1]
    }
    area = len(valuable) + len(rest)
    additional = unseen_piece_minimum(rest, marks, rows, allowed_grades)
    minimum = sum(bool(m.get("high_only")) or m.get("q") in ("S", "Z") for m in marks) + additional
    notes = []
    while rest:
        first = min(rest, key=lambda p: (p[1], p[0]))
        stack = [first]
        part = set(stack)
        rest.remove(first)
        closed = True
        while stack:
            x, y = stack.pop()
            for near in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if near in rest:
                    rest.remove(near)
                    stack.append(near)
                    part.add(near)
                elif near not in part and near not in solid and 1 <= near[0] <= 12 and 1 <= near[1] <= rows:
                    closed = False
        if not closed:
            continue
        w = max(x for x, y in part) - min(x for x, y in part) + 1
        h = max(y for x, y in part) - min(y for x, y in part) + 1
        rect = w * h == len(part)
        candidates = [g for g in allowed_grades if rect and candidate_indices(w, h, g, "", 0)]
        outline = f"{w}×{h}" if rect else f"{len(part)}格"
        single = "或".join("金" if g == "S" else "红" for g in candidates)
        desc = f"单件可为{single}" if single else "至少两件"
        notes.append(f"{first[1]}行{first[0]}列 {outline} · {desc}")
    exact = {
        (f["scope"], f["kind"]): int(float(f["value"]))
        for f in stats
        if f["kind"] in ("件数", "占格")
        and float(f.get("upper", f["value"])) == float(f["value"])
    }
    if covered_count == len(marks) and not additional:
        exact.setdefault(("全部", "件数"), covered_count)
    facts = []
    for kind, lower in (("占格", area), ("件数", minimum)):
        upper = 12 * rows
        if all((g, kind) in exact for g in "CBA"):
            low_total = sum(exact[g, kind] for g in "CBA")
            upper -= low_total
            if kind == "件数" and all((g, "占格") in exact for g in "CBA"):
                upper = min(
                    upper,
                    minimum - additional + 12 * rows - sum(exact[g, "占格"] for g in "CBA") - len(valuable),
                )
            total = exact.get(("全部", kind))
            if total is not None and total - low_total >= lower:
                lower = upper = total - low_total
        if lower and upper >= lower:
            facts.append(dict(scope="金红", kind=kind, value=lower, upper=upper))
    return facts, notes


def constrain_outlines(marks, rows):
    if not rows:
        return marks
    occupied = set()
    anchors = {(m["x"], m["y"]) for m in marks if m.get("x") and m.get("y")}
    for m in marks:
        if m.get("w") and not m.get("dashed") and m.get("x") and m.get("y"):
            occupied.update(
                (x, y)
                for x in range(m["x"], m["x"] + m["w"])
                for y in range(m["y"], m["y"] + m["h"])
            )
    result = []
    for m in marks:
        if (m.get("w") and not m.get("dashed")) or not m.get("x") or not m.get("y"):
            result.append(m)
            continue
        x, y = m["x"], m["y"]
        blocked = occupied | (anchors - {(x, y)})

        def fits(w, h):
            for left in anchor_starts(x, w, 12, m.get("q")):
                for top in anchor_starts(y, h, rows, m.get("q")):
                    if all(
                        (xx + 1, yy + 1) not in blocked
                        for yy in range(top, top + h)
                        for xx in range(left, left + w)
                    ):
                        return True
            return False

        shapes = {s for s in SHAPES if fits(*s)}
        existing = set(m.get("possible_ids") or ())
        candidates = candidate_indices(
            0,
            0,
            m.get("q") or "",
            m.get("cat") or "",
            m.get("id") or 0,
            tuple(m.get("excluded_cats", ())),
        )
        ids = tuple(
            ITEMS[i]["id"]
            for i in candidates
            if (ITEMS[i]["w"], ITEMS[i]["h"]) in shapes
            and (not existing or ITEMS[i]["id"] in existing)
        )
        result.append(dict(m, possible_ids=ids or (-1,)))
    return result


def partial_candidates(marks, rows, role, turn, stats, weights):
    if not rows:
        return marks, []
    marks = constrain_outlines(marks, rows)
    confirmed = {q: sum(m.get("q") == q for m in marks) for q in GRADES}
    full_grades = {
        s["scope"]
        for s in stats
        if s.get("kind") == "件数"
        and s["scope"] in GRADES
        and float(s.get("upper", s["value"])) == confirmed[s["scope"]]
    }
    output = []
    predictions = []
    for m in marks:
        output.append(m)
        if (m.get("w") and not m.get("dashed")) or not m.get("possible_ids") or m.get("id"):
            continue
        x, y = m["x"], m["y"]
        excluded = set(full_grades) if not m.get("q") else set()
        if role == "雅" and not m.get("q"):
            excluded.update("CBA"[: max(0, min(3, turn))])
        ids = set(m["possible_ids"])
        pool = [i for i, item in enumerate(ITEMS) if item["id"] in ids and item["q"] not in excluded]
        if not pool:
            continue
        output[-1] = dict(m, possible_ids=tuple(ITEMS[i]["id"] for i in pool))
        four = [i for i in pool if ITEMS[i]["q"] == "S" and ITEMS[i]["w"] * ITEMS[i]["h"] == 4]
        share = sum(weights[i] for i in four) / sum(weights[i] for i in pool)
        four_shapes = "、".join(
            f"{w}×{h}" for w, h in sorted({(ITEMS[i]["w"], ITEMS[i]["h"]) for i in four})
        )
        grades = " / ".join(q for q in reversed(GRADES) if any(ITEMS[i]["q"] == q for i in pool))
        sizes = sorted({ITEMS[i]["w"] * ITEMS[i]["h"] for i in pool})
        areas = "、".join(map(str, sizes)) + "格"
        hint = f"四格金 {four_shapes} · {share:.0%}" if four else "—"
        if m.get("q") and len(sizes) <= 2:
            total = sum(weights[i] for i in pool)
            hint = " / ".join(
                f"{sum(weights[i] for i in pool if ITEMS[i]['w'] * ITEMS[i]['h'] == size) / total:.0%}"
                for size in sizes
            )
        predictions.append((f"{y}行{x}列", m.get("cat") or "未知", grades, areas, hint))
    return output, predictions


def layout(marks, rows):
    if not rows:
        return None
    points = []
    for m in marks:
        if not m.get("x") or not m.get("y"):
            return None
        w, h = (0, 0) if m.get("dashed") else (m.get("w") or 0, m.get("h") or 0)
        points.append(
            (
                m["x"] - 1,
                m["y"] - 1,
                w,
                h,
                m.get("q") or "",
                m.get("cat") or "",
                m.get("id") or 0,
                tuple(m.get("excluded_cats", ())),
            )
        )
    return from_points(tuple(points), rows)


@lru_cache(maxsize=32)
def covered_layouts(anchors, shapes, rows, floors=(), widths=(), history=(), corners=()):
    def rectangle(x, y, w, h):
        return sum(((1 << w) - 1) << (12 * j + x) for j in range(y, y + h))

    domain = sum(((1 << w) - 1) << (12 * y) for y, w in enumerate(widths or (12,) * rows))
    required = sum(((1 << w) - 1) << (12 * y) for y, w in enumerate(floors))
    occupied = 0
    unknown = []
    for i, (x, y, w, h) in enumerate(anchors):
        if not (1 <= x <= 12) or not (1 <= y <= rows):
            return ()
        if x + (w or 1) > 13 or y + (h or 1) > rows + 1:
            return ()
        mask = rectangle(x - 1, y - 1, w or 1, h or 1)
        if (mask & occupied) or (mask & ~domain):
            return ()
        occupied |= mask
        if not w:
            unknown.append(i)
    options = {}
    for i in unknown:
        x, y, _, _ = anchors[i]
        anchor = rectangle(x - 1, y - 1, 1, 1)
        options[i] = []
        for w, h in shapes[i]:
            for left in anchor_starts(x, w, 12, corners and corners[i]):
                for top in anchor_starts(y, h, rows, corners and corners[i]):
                    mask = rectangle(left, top, w, h) ^ anchor
                    if mask & (occupied | ~domain):
                        continue
                    options[i].append((i, mask, w, h))
    selected = [(w, h) for _, _, w, h in anchors]
    layouts = {}
    visits = 0

    def place(filled, slots):
        nonlocal visits
        visits += 1
        if visits > 4096:
            return
        needed = required & ~filled
        for y in range(rows):
            row = (filled >> (12 * y)) & 4095
            needed |= (((1 << row.bit_length()) - 1) ^ row) << (12 * y)
        if not slots:
            if not needed:
                key = (tuple(selected), (filled.bit_length() + 11) // 12)
                layouts[key] = layouts.get(key, 0) + bottom_empty_weight(filled, history)
            return
        available = [[p for p in options[i] if not (p[1] & filled)] for i in slots]
        best = min(available, key=len)
        if not best:
            return
        while needed:
            bit = needed & -needed
            hits = [p for group in available for p in group if p[1] & bit]
            if not hits:
                return
            if len(hits) < len(best):
                best = hits
            needed ^= bit
        for i, mask, w, h in best:
            selected[i] = (w, h)
            place(filled | mask, slots - {i})
            if visits > 4096:
                return

    place(occupied, set(unknown))
    return tuple(layouts.items()) if visits <= 4096 else ()


def closed_last_rows(marks, edges, dark):
    if len(edges) < 2 or any(x != 12 for x in edges[:-2]) or not edges[-2] or edges[-1]:
        return -1
    rows = len(edges)
    pocket = {(x, rows) for x in range(1, 13)} | {(x, rows - 1) for x in range(edges[-2] + 1, 13)}
    if not pocket.issubset(dark):
        return -1
    solid = {
        (x, y)
        for m in marks
        if m.get("w") and not m.get("dashed")
        for x in range(m["x"], m["x"] + m["w"])
        for y in range(m["y"], m["y"] + m["h"])
    }
    for x, y in pocket:
        for p in ((x - 1, y), (x + 1, y), (x, y - 1)):
            if 1 <= p[0] <= 12 and 1 <= p[1] <= rows and p not in pocket and p not in solid:
                return -1
    return 12 - edges[-2]


@lru_cache(maxsize=512)
def pocket_items(upper, lower, start, shapes):
    mask = (((1 << upper) - 1) << start) | (((1 << lower) - 1) << 12)

    @lru_cache(None)
    def fill(bits):
        if not bits:
            return 0
        pos = (bits & -bits).bit_length() - 1
        y, x = divmod(pos, 12)
        best = 25
        for w, h in shapes:
            if x + w > 12 or y + h > 2:
                continue
            block = sum(((1 << w) - 1) << (pos + 12 * i) for i in range(h))
            if (bits & block) != block:
                continue
            best = min(best, 1 + fill(bits ^ block))
        return best

    return fill(mask)


@lru_cache(maxsize=128)
def from_points(points, rows):
    occupied = [0] * rows
    grade = [0] * 5
    cats = [0] * 6
    subtotal = 0
    partial = 0
    for point in points:
        x, y, w, h, q, cat, item_id = point[:7]
        sw, sh = w or 1, h or 1
        if min(x, y) < 0 or x + sw > 12 or y + sh > rows:
            return None
        block = ((1 << sw) - 1) << x
        for line in range(y, y + sh):
            if occupied[line] & block:
                return None
            occupied[line] |= block
        partial += int(not w)
        if q:
            grade[GRADES.index(q)] += 1
        if cat:
            cats[CATEGORIES.index(cat)] += 1
        subtotal += visible_price(w, h, q, cat, item_id, *point[7:])
    used = sum(line.bit_count() for line in occupied)
    caps = []
    positions = []
    for w, h in SHAPES:
        count = 0
        union = [0] * rows
        for top in range(rows - h + 1):
            common = 4095
            for line in occupied[top : top + h]:
                common &= ~line
            starts = common
            for shift in range(1, w):
                starts &= common >> shift
            count += starts.bit_count()
            cover = starts
            for shift in range(1, w):
                cover |= starts << shift
            for line in range(top, top + h):
                union[line] |= cover
        caps.append(min(count, sum(line.bit_count() for line in union) // (w * h)))
        positions.append(count / (12 * rows))
    right_edges = tuple(mask.bit_length() for mask in occupied)
    deepest = max((i for i, n in enumerate(right_edges, 1) if n), default=0)
    profile = tuple(n / 12 for n in right_edges) + (0.0,) * (12 - rows)
    features = (
        len(points),
        used,
        partial,
        np.log1p(subtotal / 10000),
        *grade,
        *cats,
        *positions,
        deepest / rows,
        *profile,
    )
    return Layout(used, tuple(caps), features, right_edges, outer_edges(right_edges))
