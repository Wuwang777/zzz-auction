"""Offline calibration of Miyabi's residual S/Z value per occupied cell."""

from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class DarkRate:
    examples: tuple[tuple[int, int, float], ...]
    bandwidth: float | None
    robust: bool = False

    @classmethod
    def fit(cls, records, bandwidth=12.0, *, robust=False):
        examples = []
        for record in records:
            board = record.get("settled_board") or {}
            if board.get("status") != "complete":
                continue
            shown = [item for item in board["items"] if item["rarity"] in ("C", "B", "A")]
            dark = [item for item in board["items"] if item["rarity"] in ("S", "Z")]
            if not shown or not dark:
                continue
            # Geometry of the synthetic R3 observation, before knowing dark items.
            last = max((item["r"] + item["h"] - 1) * 12 + item["c"] + item["w"] for item in shown)
            required = last - sum(item["cells"] for item in shown)
            occupied = sum(item["cells"] for item in dark)
            dark_rate = sum(item["exact_value"] for item in dark) / occupied
            examples.append((required, occupied, dark_rate))
        return cls(tuple(examples), bandwidth, robust)

    def __call__(self, required, baseline):
        # Eight equivalent observations centered on the existing rule smooth small samples.
        evidence = [(baseline, 8.0)]
        for area, occupied, rate in self.examples:
            weight = exp(-0.5 * ((required - area) / self.bandwidth) ** 2) if self.bandwidth else 1.0
            if self.robust:
                weight *= min(1.0, occupied / 12)
            evidence.append((rate, weight))
        mass = sum(weight for _, weight in evidence)
        if not self.robust:
            return sum(weight * rate for rate, weight in evidence) / mass
        remaining = mass / 2
        for rate, weight in sorted(evidence):
            remaining -= weight
            if remaining <= 0:
                return rate
