"""Experimental inventory posterior with CP-SAT placement feasibility."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import exp, log
from random import Random

from ortools.sat.python import cp_model

from .catalog import RARITY_ORDER
from .clues import parse_text_clues
from .shape_sampling import ShapeSampler, group_catalog
from .tier_rules import MID_RULE


GRADES = tuple(RARITY_ORDER)
ROWS, COLS = 10, 12
COUNT_OFFSETS = {-2: 1, -1: 2, 0: 4, 1: 2, 2: 1}
COUNT_OFFSETS_RARE = {-1: 1, 0: 8, 1: 1}
MIN_EFFECTIVE_SAMPLES = 8


@lru_cache(maxsize=32)
def rectangles(shape):
    w, h = shape
    return tuple(
        frozenset((r + dy) * COLS + c + dx for dx in range(w) for dy in range(h))
        for r in range(ROWS - h + 1) for c in range(COLS - w + 1)
    )


class BoardPacking:
    def __init__(self, visible, *, require_interior=False, packed_prefix=False):
        self.anchors = frozenset(item["r"] * COLS + item["c"] for item in visible if item["dashed"])
        occupied = []
        for item in visible:
            r, c = item["r"], item["c"]
            if item["dashed"]:
                if not (0 <= r < ROWS and 0 <= c < COLS):
                    raise ValueError("invalid dashed anchor")
                continue
            w, h = item["w"], item["h"]
            if not (0 <= r <= ROWS - h and 0 <= c <= COLS - w and w > 0 and h > 0):
                raise ValueError("invalid visible rectangle")
            occupied.extend((r + dy) * COLS + c + dx for dx in range(w) for dy in range(h))
        fixed = self.anchors | set(occupied)
        if len(fixed) != len(occupied) + sum(bool(item["dashed"]) for item in visible):
            raise ValueError("overlapping visible rectangles")
        self.free = frozenset(range(ROWS * COLS)) - fixed
        self.packed_prefix = packed_prefix
        self.fixed_cells = len(fixed)
        self.required = frozenset()
        prefix_evidence = fixed if packed_prefix else occupied if require_interior else ()
        if prefix_evidence:
            self.required = frozenset(range(max(prefix_evidence))) & self.free
        self.options = {}
        self.cache = {}

    def placements(self, shape, anchor):
        key = shape, anchor
        if key not in self.options:
            if anchor is None:
                self.options[key] = tuple(cells for cells in rectangles(shape) if cells <= self.free)
            else:
                self.options[key] = tuple(
                    cells - {anchor} for cells in rectangles(shape)
                    if anchor in cells and cells - {anchor} <= self.free
                )
        return self.options[key]

    def feasible(self, shaped_anchors, hidden_shapes):
        groups = tuple(sorted(Counter(hidden_shapes).items()))
        key = tuple(shaped_anchors), groups
        if key in self.cache:
            return self.cache[key]
        result = self._solve(key[0], groups)
        self.cache[key] = result
        return result

    def _solve(self, shaped_anchors, groups):
        cells_needed = sum(w * h - 1 for _, (w, h) in shaped_anchors)
        cells_needed += sum(w * h * count for (w, h), count in groups)
        if not len(self.required) <= cells_needed <= len(self.free):
            return False
        # The inventory fixes the full prefix length. Non-overlap plus area
        # conservation then fills the prefix, including its hidden end.
        occupied_limit = self.fixed_cells + cells_needed if self.packed_prefix else ROWS * COLS
        required = () if self.packed_prefix else self.required
        model = cp_model.CpModel()
        by_cell = defaultdict(list)
        # Cells reserved by fixed rectangles and other anchors are excluded up front.
        # A 1×1 hidden item can use any leftover cell. The area check reserves all of them.
        requirements = [(shape, anchor, 1) for anchor, shape in shaped_anchors if shape != (1, 1)]
        requirements.extend((shape, None, count) for shape, count in groups if shape != (1, 1))
        for index, (shape, anchor, count) in enumerate(requirements):
            placements = self.placements(shape, anchor)
            if self.packed_prefix:
                placements = tuple(cells for cells in placements if max(cells) < occupied_limit)
            if len(placements) < count:
                return False
            selected = []
            for j, cells in enumerate(placements):
                var = model.new_bool_var(f"place_{index}_{j}")
                selected.append(var)
                for cell in cells:
                    by_cell[cell].append(var)
            model.add(sum(selected) == count)
        for cell, choices in by_cell.items():
            if cell not in required and len(choices) > 1:
                model.add_at_most_one(choices)
        if required:
            # A required cell left by larger pieces needs one of the reserved 1×1 pieces.
            singletons = next((count for shape, count in groups if shape == (1, 1)), 0)
            singletons -= sum(cell not in by_cell for cell in required)
            if singletons < 0:
                return False
            leftovers = []
            for cell in sorted(required):
                choices = by_cell.get(cell, [])
                if not choices:
                    continue
                if singletons:
                    leftover = model.new_bool_var(f"leftover_{cell}")
                    model.add_exactly_one([*choices, leftover])
                    leftovers.append(leftover)
                else:
                    model.add_exactly_one(choices)
            if leftovers:
                model.add(sum(leftovers) <= singletons)
        if not requirements:
            return True
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_deterministic_time = 0.035
        result = solver.solve(model)
        if result in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            return True
        return False if result == cp_model.INFEASIBLE else None


@dataclass(frozen=True)
class Posterior:
    mean: int | None
    p15: int | None
    p50: int | None
    p85: int | None
    feasible: int
    unknown: int
    effective_samples: float
    status: str
    required_cells: int = 0


def summarize_samples(samples, unknown, required_cells=0):
    if not samples:
        return Posterior(None, None, None, None, 0, unknown, 0.0, "no_feasible_samples", required_cells)
    largest = max(weight for _, weight in samples)
    weighted = sorted((value, exp(weight - largest)) for value, weight in samples)
    total = sum(weight for _, weight in weighted)
    ess = total ** 2 / sum(weight ** 2 for _, weight in weighted)
    targets = iter((0.15, 0.50, 0.85))
    target = next(targets, None)
    cuts = []
    cumulative = 0.0
    for value, weight in weighted:
        cumulative += weight / total
        while target is not None and cumulative >= target:
            cuts.append(value)
            target = next(targets, None)
    status = "ok" if ess >= MIN_EFFECTIVE_SAMPLES else "low_effective_samples"
    return Posterior(round(sum(v * w for v, w in weighted) / total), *cuts,
                     len(samples), unknown, round(ess, 2), status, required_cells)


def visible_slots(visible, catalog, weights, ceiling):
    options = []
    for item in visible:
        shapes = item.get("feasible_shapes") if item["dashed"] else [(item["w"], item["h"])]
        shapes = {tuple(shape) for shape in (shapes or [(1, 1)])}
        rarity = item.get("rarity")
        category = item.get("category")
        exact_value = item.get("exact_value")
        candidates = [
            entry for entry in catalog
            if (entry.width, entry.height) in shapes
            and RARITY_ORDER[entry.rarity] <= ceiling
            and (rarity not in RARITY_ORDER or entry.rarity == rarity)
            and (category is None or entry.category == category)
            and (exact_value is None or entry.value == exact_value)
        ]
        exact_id = item.get("exact_idx")
        if exact_id is not None:
            candidates = [entry for entry in candidates if entry.idx == exact_id]
        if not candidates:
            return None
        options.append((candidates, [weights[entry.idx] * MID_RULE.rarity_prior[entry.rarity]
                                     for entry in candidates]))
    return options


def fit_prior(catalog, history):
    counts = Counter()
    templates = []
    for record in history:
        board = record.get("settled_board") or {}
        if board.get("status") == "complete":
            counts.update(item["exact_idx"] for item in board["items"])
            grades = Counter(item["rarity"] for item in board["items"])
            templates.append(tuple(grades[grade] for grade in GRADES))
    by_rarity = {grade: [item for item in catalog if item.rarity == grade] for grade in GRADES}
    weights = {}
    for grade, items in by_rarity.items():
        base = [max(1, item.value) ** -MID_RULE.get_value_power(grade) for item in items]
        mass = sum(base)
        total = 12 + sum(counts[item.idx] for item in items)
        for item, weight in zip(items, base, strict=True):
            weights[item.idx] = (counts[item.idx] + 12 * weight / mass) / total
    # Two prior pseudo-boards with counts derived from the existing tier prior.
    defaults = [round(32 * MID_RULE.rarity_prior[grade]) for grade in GRADES[:-1]]
    templates.extend((tuple([*defaults, 0]), tuple([*defaults, 1])))
    return by_rarity, weights, templates


def count_options(templates, observed, revealed, exact_counts, ceiling, log_cache):
    key = tuple(observed[grade] for grade in GRADES)
    if key in log_cache:
        return log_cache[key]
    proposals = []
    for template in templates:
        outcomes, log_mass = [], 0.0
        for grade, center in zip(GRADES, template, strict=True):
            minimum = observed[grade]
            exact = exact_counts.get(grade)
            kernel = COUNT_OFFSETS_RARE if grade == "Z" else COUNT_OFFSETS
            masses = Counter()
            for offset, mass in kernel.items():
                masses[max(0, center + offset)] += mass
            # Proposal truncation improves efficiency. Retain its mass in the importance weight.
            legal = [(count - minimum, mass * (0.2 ** (count - minimum) if grade in revealed else 1.0))
                     for count, mass in masses.items()
                     if count >= minimum and (exact is None or exact == count)
                     and (RARITY_ORDER[grade] <= ceiling or count == 0)]
            if not legal:
                break
            values, weights = zip(*legal)
            outcomes.append((values, weights))
            log_mass += log(sum(weights) / sum(masses.values()))
        if len(outcomes) == len(GRADES):
            proposals.append((outcomes, log_mass))
    if proposals:
        outcomes, logs = zip(*proposals)
        maximum = max(logs)
        relative = [exp(weight - maximum) for weight in logs]
        result = outcomes, relative, maximum + log(sum(relative) / len(templates))
    else:
        result = (), (), 0.0
    log_cache[key] = result
    return result


def evidence_weight(inventory, facts, lower):
    totals_r, totals_c, cells_r, counts_r, counts_c = (Counter() for _ in range(5))
    totals_size, counts_size = Counter(), Counter()
    total = cells = 0
    for item in inventory:
        size = item.width * item.height
        total += item.value
        cells += size
        totals_r[item.rarity] += item.value
        totals_c[item.category] += item.value
        cells_r[item.rarity] += size
        counts_r[item.rarity] += 1
        counts_c[item.category] += 1
        totals_size[size] += item.value
        counts_size[size] += 1
    if facts["total_item_count"] is not None and len(inventory) != facts["total_item_count"]:
        return total, None
    if facts["max_rarity"] and not counts_r[facts["max_rarity"]]:
        return total, None
    if any(counts_r[grade] != count for grade, count in facts["rarity_count"].items()):
        return total, None

    # A small outlier component allows uncertain OCR fields to disagree.
    # Widths are observation-model assumptions fixed before the replay.
    def observed_weight(actual, expected, width):
        return log(0.025 + 0.975 * exp(-0.5 * ((actual - expected) / width) ** 2))

    weight = observed_weight(min(total, lower), lower, 50000)
    for field, values, floor in (("rarity_cells", cells_r, 1.0),
                                 ("rarity_total", totals_r, 5000),
                                 ("cat_total", totals_c, 5000)):
        for key, expected in facts[field].items():
            weight += observed_weight(values[key], expected, max(floor, expected * 0.025))
    for field, values, denominators in (("rarity_avg", totals_r, counts_r),
                                        ("cat_avg", totals_c, counts_c),
                                        ("size_avg", totals_size, counts_size)):
        for key, expected in facts[field].items():
            estimate = values[key] / max(1, denominators[key])
            weight += observed_weight(estimate, expected, max(1000, expected * 0.025))
    if facts["all_cell_avg"] is not None:
        avg = facts["all_cell_avg"]
        weight += observed_weight(total / max(cells, 1), avg, max(500, avg * 0.025))
    return total, weight


def estimate(snapshot, clues, agent, round_seen, catalog, history, *, draws, seed,
             require_interior=False, packed_prefix=False, conditioned_shapes=False):
    board = snapshot["board"]
    visible = board["items"]
    facts = parse_text_clues(clues)
    ceiling = RARITY_ORDER.get(facts["max_rarity"], max(RARITY_ORDER.values()))
    revealed = set(facts["rar_outlines_shown"])
    if agent == "miyabi":
        revealed.update("CBA"[:min(3, round_seen)])
    if facts["all_outlines_shown"]:
        revealed.update(GRADES)
    by_rarity, weights, templates = fit_prior(catalog, history)
    slots = visible_slots(visible, catalog, weights, ceiling)
    try:
        geometry_visible = not board.get("has_chat_sticker")
        packing = BoardPacking(visible, require_interior=require_interior and geometry_visible,
                               packed_prefix=(packed_prefix or conditioned_shapes) and geometry_visible)
    except ValueError:
        return Posterior(None, None, None, None, 0, 0, 0.0, "invalid_geometry")
    if slots is None:
        return Posterior(None, None, None, None, 0, 0, 0.0, "empty_catalog_candidates", len(packing.required))

    rng = Random(seed)
    samples, unknown, count_cache = [], 0, {}
    if conditioned_shapes:
        sampler = ShapeSampler(GRADES, by_rarity, weights, packing)
        groups = [group_catalog(candidates, masses) for candidates, masses in slots]
        slot_shapes = [(tuple(group), [sum(mass) for _, mass in group.values()]) for group in groups]
        required_count = facts["total_item_count"]
        hidden_count = None if required_count is None else required_count - len(visible)
        for _ in range(draws):
            seen_shapes = [rng.choices(keys, weights=mass)[0] for keys, mass in slot_shapes]
            anchors = [(item["r"] * COLS + item["c"], shape)
                       for item, (_, shape) in zip(visible, seen_shapes, strict=True) if item["dashed"]]
            hidden_shapes, weight = [], 0.0
            if not facts["all_outlines_shown"]:
                proposals, mass, weight = count_options(
                    templates, Counter(grade for grade, _ in seen_shapes),
                    revealed, facts["rarity_count"], ceiling, count_cache,
                )
                if not proposals:
                    continue
                counts = rng.choices(proposals, weights=mass)[0]
                anchor_area = sum(w * h - 1 for _, (w, h) in anchors)
                proposal = sampler.draw(rng, counts, max(0, len(packing.required) - anchor_area),
                                        len(packing.free) - anchor_area, hidden_count)
                if proposal is None:
                    continue
                hidden_shapes, area_weight = proposal
                weight += area_weight
            valid = packing.feasible(anchors, [shape for _, shape in hidden_shapes])
            if valid is None:
                unknown += 1
            if not valid:
                continue
            pools = [group[key] for group, key in zip(groups, seen_shapes, strict=True)]
            pools.extend(sampler.pools[key] for key in hidden_shapes)
            inventory = [rng.choices(items, weights=mass)[0] for items, mass in pools]
            total, clue_weight = evidence_weight(inventory, facts, snapshot.get("est_low") or 0)
            if clue_weight is not None:
                samples.append((total, weight + clue_weight))
        return summarize_samples(samples, unknown, len(packing.required))

    hidden_weights = {grade: [weights[item.idx] for item in pool] for grade, pool in by_rarity.items()}
    for _ in range(draws):
        fixed = [rng.choices(candidates, weights=mass)[0] for candidates, mass in slots]
        hidden, count_evidence = [], 0.0
        if not facts["all_outlines_shown"]:
            seen = Counter(item.rarity for item in fixed)
            proposals, mass, count_evidence = count_options(
                templates, seen, revealed, facts["rarity_count"], ceiling, count_cache,
            )
            if not proposals:
                continue
            counts = rng.choices(proposals, weights=mass)[0]
            hidden = [
                item for grade, (options, relative) in zip(GRADES, counts, strict=True)
                for item in rng.choices(by_rarity[grade], weights=hidden_weights[grade],
                                        k=rng.choices(options, weights=relative)[0])
            ]
        total, clue_weight = evidence_weight(fixed + hidden, facts, snapshot.get("est_low") or 0)
        if clue_weight is None:
            continue
        anchors = [(observed["r"] * COLS + observed["c"], (entry.width, entry.height))
                   for observed, entry in zip(visible, fixed, strict=True) if observed["dashed"]]
        valid = packing.feasible(anchors, [(item.width, item.height) for item in hidden])
        if valid:
            samples.append((total, count_evidence + clue_weight))
        elif valid is None:
            unknown += 1
    return summarize_samples(samples, unknown, len(packing.required))
