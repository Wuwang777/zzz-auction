"""Fit the current board's clue-equivalent groups without blocking capture."""

from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import monotonic
import logging
import numpy as np

from .calculator_groups import BoardInfeasible, grouped_price_draws
from .calculator_model import (
    PriceDistribution,
    bounds,
    catalog_weights,
    current_distribution,
    packing_footprint,
    sample_key,
    tile_indices,
    table_budgets,
    quick_board_projection,
    with_outlines,
    weighted_quantiles,
)
from .calculator_trials import (
    board_profiles,
    partial_trials,
    residual_pools,
    counted_layouts,
    shape_groups,
    compatible_trials,
    PRICE,
    GRADE,
    HIGH_VALUE_CATEGORY_GOLD_RED,
)
from .calculator_rooms import tail_weight, red_count_weight


class SearchStopped(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    distribution: PriceDistribution | None = None
    band: tuple | None = None
    samples: tuple | None = None
    layouts: int = 0
    draws: int = 0
    red_means: tuple = ()
    default_overruled: bool = False
    infeasible: bool = False
    finished: bool = False
    failed: bool = False
    high_value_count: float | None = None


class BoardSearch:
    def __init__(self, limits, deadline, observed=None, cases=(), parent=None):
        self.cases = cases
        self.parent = parent
        self.observed = observed
        self.limits = limits
        self.deadline = deadline
        self.result = SearchResult()
        self.cancelled = False
        self.budget_high_value_count = None
        self.budget_values = ()
        self.budget_ranges = ()

    def check(self):
        if self.parent:
            self.parent.check()
        if self.cancelled or monotonic() >= self.deadline:
            raise SearchStopped

    def current(self):
        if not self.result.finished and monotonic() >= self.deadline:
            self.cancelled = True
            self.result = replace(self.result, finished=True)
        return self.result

    def publish(self, values, mass, source, layouts, reds, layout_masses, high_value_counts=None):
        self.check()
        mass = np.asarray(mass, dtype=float)
        mass = mass / mass.sum()
        evidence = np.asarray(layout_masses, dtype=float)
        effective = float(evidence.sum() ** 2 / (evidence @ evidence))
        prices, odds = values, mass
        combined = float(mass @ high_value_counts) if high_value_counts is not None else self.budget_high_value_count
        if self.budget_values:
            bins = np.asarray([mass[(values >= lo) & (values <= hi)].sum() for lo, hi in self.budget_ranges])
            breadth = 1.0 / (len(bins) * (bins @ bins))
            verified = breadth * effective / (effective + len(bins))
            if combined is not None and self.budget_high_value_count is not None:
                combined = (1 - verified) * self.budget_high_value_count + verified * combined
            prior = np.asarray(self.budget_values)
            prices = np.r_[prior, values]
            odds = np.r_[np.full(len(prior), (1 - verified) / len(prior)), verified * mass]
        band = tuple(int(round(v / 50) * 50) for v in weighted_quantiles(prices, odds, [0.1, 0.9]))
        dist = current_distribution(prices, odds, source, self.limits, effective)
        means = {}
        for n in (0, 1, 2):
            ix = reds == n
            if ix.any():
                means[n] = round(float(np.average(values[ix], weights=mass[ix])))
        self.result = SearchResult(
            dist,
            band,
            (values, mass, None),
            layouts,
            len(values),
            tuple(means.items()),
            self.result.default_overruled,
            high_value_count=combined,
        )


class SamplingSlice:
    def __init__(self, job, deadline):
        self.job = job
        self.deadline = deadline

    def check(self):
        self.job.check()
        if monotonic() >= self.deadline:
            raise TimeoutError


def solve_board(state, job):
    main_end = job.deadline - (min(5.0, max(0.0, job.deadline - monotonic()) * 0.35) if job.cases else 0.0)
    try:
        sample_board(state, job, main_end)
    except BoardInfeasible:
        if job.observed is None:
            raise
        job.result = SearchResult(default_overruled=True)
        sample_board(job.observed, job, main_end)
    means = dict(job.result.red_means)
    missing = [(n, case) for n, case in job.cases if n not in means]
    for index, (n, case) in enumerate(missing):
        job.check()
        now = monotonic()
        end = now + (job.deadline - now) / (len(missing) - index)
        branch = BoardSearch(None, end, parent=job)
        try:
            sample_board(case, branch, end)
        except BoardInfeasible:
            means[n] = None
        except SearchStopped:
            pass
        if branch.result.distribution:
            means[n] = branch.result.distribution.mean
        job.result = replace(job.result, red_means=tuple(means.items()))


def budget_ranges(limits, values):
    low, high = limits
    cuts = sorted(
        {
            int(v) // 50 * 50
            for v in np.quantile(values, [0.2, 0.4, 0.6, 0.8])
            if low <= int(v) // 50 * 50 < high
        }
    )
    return tuple(zip((low, *(v + 50 for v in cuts)), (*cuts, high)))


def sample_board(state, job, end):
    space = state.space
    facts = with_outlines(state.facts, space)
    if space.covered_count is not None:
        facts = (*facts, ('全部/件数', space.covered_count, space.covered_count))
    area = bounds(state.tiles, facts, state.rows, space.free_caps, metric='area')
    if not area:
        raise BoardInfeasible
    floors, widths = packing_footprint(state)
    pools, hidden = residual_pools(tuple(tile_indices(t) for t in state.tiles), facts)
    if any(not pool for pool in pools):
        raise BoardInfeasible
    weights = catalog_weights(sample_key(state))
    rng = np.random.default_rng(53073)
    corners = tuple(bool(t[2]) for t in state.tiles)
    job.limits = bounds(state.tiles, facts, state.rows, space.free_caps)
    n = next((int(lo) for key, lo, hi in facts if key == '全部/件数' and lo == hi), None)
    if n == len(pools) + 1 and all(len(pool) == 1 for pool in pools) and hidden:
        layouts = counted_layouts(
            space.anchors,
            pools,
            hidden,
            facts,
            state.rows,
            1,
            area,
            job,
            (floors, widths),
            space.bottom_history,
            corners,
        )
        options = dict(shape_groups(hidden))
        known = [pool[0] for pool in pools]
        totals, masses, reds, combined = [], [], [], []
        for shapes, multiplicity in (layouts or {}).items():
            ids = np.array(options[shapes[-1]])
            picks = np.array([np.full(len(ids), i) for i in known] + [ids])
            keep = compatible_trials(picks, facts, len(pools))
            totals.extend(PRICE[picks[:, keep]].sum(axis=0))
            reds.extend((GRADE[picks[:, keep]] == 4).sum(axis=0))
            combined.extend(HIGH_VALUE_CATEGORY_GOLD_RED[picks[:, keep]].sum(axis=0))
            masses.extend(multiplicity * weights[ids[keep]])
        if totals:
            totals, reds = np.asarray(totals), np.asarray(reds)
            masses = np.asarray(masses) * red_count_weight(reds) * tail_weight(totals, state.entry)
            job.publish(totals, masses, '剩余一件候选表', len(layouts), reds, masses, combined)
            return
    job.budget_values = table_budgets(state, job.limits)
    budgets = budget_ranges(job.limits, job.budget_values) if job.budget_values else ((0, float('inf')),)
    job.budget_ranges = budgets
    if job.budget_values:
        v = np.asarray(job.budget_values)
        p = np.full(len(v), 1 / len(v))
        dist = current_distribution(v, p, '表格预算粗估', job.limits, 0)
        band = tuple(map(int, weighted_quantiles(v, p, [0.1, 0.9])))
        projection = quick_board_projection(state)
        job.budget_high_value_count = projection.high_value_count if projection else None
        job.result = replace(job.result, distribution=dist, band=band, high_value_count=job.budget_high_value_count)
    has_price = any(key.split('/')[1] in ('每格均价', '单件均价', '总价') for key, _, _ in facts)
    values, masses, red_counts, layout_masses, high_value_counts = [], [], [], [], []
    control = SamplingSlice(job, min(end - 0.2, monotonic() + max(0.25, min(3.0, (end - monotonic()) * 0.35))))
    for attempt in range(48):
        try:
            control.check()
            profiles = board_profiles(floors, area, 2 * len(budgets), rng, widths)
            if not len(profiles):
                raise BoardInfeasible
            trials = partial_trials(
                space.anchors,
                pools,
                hidden,
                facts,
                profiles,
                weights,
                (),
                conditional=True,
                board_only=True,
                domain=(floors, widths),
                history=space.bottom_history,
                corners=corners,
                budgets=[budgets[i] for i in rng.permutation(len(profiles)) % len(budgets)],
                seed=43081 + attempt,
                subtotals=(1, 2, 0)[attempt % 3] if has_price else 0,
                control=control,
                adjust_red=True,
                category_counts=True,
            )
        except TimeoutError:
            break
        if trials is None:
            continue
        totals, batches, mass, reds, combined = trials
        mass = mass * tail_weight(totals, state.entry)
        valid = np.isfinite(mass) & (mass > 0)
        if not valid.any():
            continue
        red_counts.append(reds[valid])
        high_value_counts.append(combined[valid])
        values.append(totals[valid])
        masses.append(mass[valid])
        layout_masses.extend(np.bincount(batches[valid], weights=mass[valid]))
        m = np.asarray(layout_masses)
        layouts = int(np.count_nonzero(m))
        job.publish(
            np.concatenate(values),
            np.concatenate(masses),
            '本盘组合推演',
            layouts,
            np.concatenate(red_counts),
            m,
            np.concatenate(high_value_counts),
        )
        control.deadline = min(end - 0.2, max(control.deadline, monotonic() + 0.15))
        observed = np.concatenate(values)
        if not all(np.any((observed >= lo) & (observed <= hi)) for lo, hi in budgets):
            continue
        control.deadline = end - 0.2
        if m.sum() ** 2 >= 64 * (m @ m):
            return
    scenarios = {}
    profiles = board_profiles(floors, area, 12, rng, widths)
    observed = np.concatenate(values) if values else np.array([])
    schedule = sorted(budgets, key=lambda b: int(((observed >= b[0]) & (observed <= b[1])).sum()))
    for index, profile in enumerate(profiles):
        budget = schedule[index % len(schedule)]
        targets = [v for v in job.budget_values if budget[0] <= v <= budget[1]]
        budget_target = float(np.median(targets)) if targets else None
        job.check()
        remaining = end - monotonic()
        if remaining < 0.35:
            return
        try:
            draw = grouped_price_draws(
                space.anchors,
                pools,
                hidden,
                state.rows,
                facts,
                weights,
                int(profile.sum()),
                min(end - 0.15, monotonic() + max(0.35, min(2.0, remaining / len(schedule)))),
                rng,
                (floors, widths),
                space.bottom_history,
                corners,
                budget,
                budget_target,
                category_counts=True,
            )
        except BoardInfeasible:
            if widths[-1] == 0 or floors != space.right_edges:
                return
            raise
        if draw is None:
            continue
        signature, totals, mass, reds, combined = draw
        key = (budget, signature)
        if key in scenarios:
            continue
        scenarios[key] = (totals, mass * tail_weight(totals, state.entry) / 256.0, reds, combined)
        gv, gm, gr, gc = zip(*scenarios.values())
        all_mass = [*layout_masses, *(m.sum() for m in gm)]
        job.publish(
            np.concatenate([*values, *gv]),
            np.concatenate([*masses, *gm]),
            '可行摆放粗估',
            int(np.count_nonzero(all_mass)),
            np.concatenate([*red_counts, *gr]),
            all_mass,
            np.concatenate([*high_value_counts, *gc]),
        )


class LiveForecast:
    def __init__(self, seconds=14):
        self.seconds = seconds
        self.condition = Condition()
        self.state = self.key = self.job = None
        self.closed = False
        self.thread = Thread(target=self.run, name='board-forecast', daemon=True)
        self.thread.start()

    def request(self, state, limits, started, observed=None, cases=()):
        key = state
        if state is not None and getattr(state, 'turn', 0) >= 2 and state.space:
            space = state.space
            key = (
                state.entry,
                state.tiles,
                state.facts,
                state.floors,
                state.rows,
                state.reference and state.reference[0],
                space.anchors,
                space.right_edges,
                space.free_caps,
                space.covered_count,
                packing_footprint(state),
                space.bottom_history,
            )
        with self.condition:
            if key is not None:
                key = (key, observed, tuple(n for n, _ in cases))
            if self.key != key:
                if self.job:
                    self.job.cancelled = True
                self.key = key
                self.state = state
                self.job = BoardSearch(limits, started + self.seconds, observed, cases) if state is not None else None
                self.condition.notify()
            return self.job

    def clear(self):
        self.request(None, None, 0)

    def close(self):
        with self.condition:
            if self.job:
                self.job.cancelled = True
            self.closed = True
            self.condition.notify()

    def run(self):
        previous = None
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or (self.job is not None and self.job is not previous))
                if self.closed:
                    return
                state, job = self.state, self.job
            previous = job
            failed = False
            try:
                job.check()
                solve_board(state, job)
            except SearchStopped:
                pass
            except BoardInfeasible:
                job.result = SearchResult(infeasible=True)
            except Exception:
                logging.exception('Current-board forecast failed')
                failed = True
            finally:
                job.result = replace(job.result, finished=True, failed=failed)
