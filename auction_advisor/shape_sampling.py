"""Condition candidate counts and shapes on board area before drawing catalog IDs."""

from collections import defaultdict
from math import log

import numpy as np


def group_catalog(candidates, weights):
    grouped = defaultdict(lambda: ([], []))
    for item, weight in zip(candidates, weights, strict=True):
        items, masses = grouped[item.rarity, (item.width, item.height)]
        items.append(item)
        masses.append(weight)
    return dict(grouped)


class ShapeSampler:
    def __init__(self, grades, by_rarity, weights, packing):
        self.grades = grades
        self.capacity = len(packing.free)
        self.pools = {}
        self.choices = {}
        self.areas = {}
        self.suffix_cache = {}
        for grade in grades:
            items = by_rarity[grade]
            pools = group_catalog(items, [weights[item.idx] for item in items])
            self.pools.update(pools)
            shapes = [(shape, sum(mass)) for (_, shape), (_, mass) in pools.items()
                      if packing.placements(shape, None)]
            self.choices[grade] = shapes
            distribution = np.zeros(self.capacity + 1)
            for (w, h), mass in shapes:
                distribution[w * h] += mass
            # Excluded shapes keep zero mass. The normalizer will account for their loss.
            self.areas[grade] = ([np.array([1.0])], np.trim_zeros(distribution, trim="b"))

    def area_mass(self, grade, count):
        cached, step = self.areas[grade]
        while len(cached) <= count:
            if not len(step) or not len(cached[-1]):
                cached.append(np.empty(0))
            else:
                cached.append(np.convolve(cached[-1], step)[:self.capacity + 1])
        return cached[count]

    def suffixes(self, options, total_count):
        key = tuple(options), total_count
        if key in self.suffix_cache:
            return self.suffix_cache[key]
        suffix = [{} for _ in self.grades] + [{0: np.array([1.0])}]
        for i in range(len(self.grades) - 1, -1, -1):
            grade = self.grades[i]
            counts, weights = options[i]
            total_weight = sum(weights)
            combinations = {}
            for count, weight in zip(counts, weights, strict=True):
                own = self.area_mass(grade, count)
                if not len(own):
                    continue
                for following_count, following in suffix[i + 1].items():
                    combined = 0 if total_count is None else following_count + count
                    if total_count is not None and combined > total_count:
                        continue
                    mass = np.convolve(own, following)[:self.capacity + 1] * (weight / total_weight)
                    target = combinations.setdefault(combined, np.zeros(self.capacity + 1))
                    target[:len(mass)] += mass
            suffix[i] = {count: np.trim_zeros(mass, trim="b") for count, mass in combinations.items()}
        self.suffix_cache[key] = suffix
        return suffix

    def draw(self, rng, options, lower, upper, total_count=None):
        """Return rarity/shape pairs and the log mass of the conditioning event."""
        if upper < lower or (total_count is not None and total_count < 0):
            return None
        suffix = self.suffixes(options, total_count)
        count_left = total_count or 0
        mass = suffix[0].get(count_left, ())
        eligible = mass[lower:upper + 1]
        normalizer = sum(eligible)
        if not normalizer:
            return None
        area_left = rng.choices(range(lower, lower + len(eligible)), weights=eligible)[0]
        selected = []
        for i, (grade, (counts, weights)) in enumerate(zip(self.grades, options, strict=True)):
            choices, masses = [], []
            for count, weight in zip(counts, weights, strict=True):
                following_count = 0 if total_count is None else count_left - count
                following = suffix[i + 1].get(following_count, ())
                own = self.area_mass(grade, count)
                for area in range(max(0, area_left - len(following) + 1), min(area_left + 1, len(own))):
                    joint = weight * own[area] * following[area_left - area]
                    if joint > 0:
                        choices.append((count, area, following_count))
                        masses.append(joint)
            count, area, count_left = rng.choices(choices, weights=masses)[0]
            area_left -= area
            for size in range(count - 1, -1, -1):
                shape_options, shape_weights = [], []
                remaining = self.area_mass(grade, size)
                for (w, h), weight in self.choices[grade]:
                    other = area - w * h
                    if 0 <= other < len(remaining) and remaining[other] > 0:
                        shape_options.append((w, h))
                        shape_weights.append(weight * remaining[other])
                shape = rng.choices(shape_options, weights=shape_weights)[0]
                selected.append((grade, shape))
                area -= shape[0] * shape[1]
        return selected, log(normalizer)
