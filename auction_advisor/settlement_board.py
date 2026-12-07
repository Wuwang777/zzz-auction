"""Extract the fully revealed 12×10 board from a settlement screenshot."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image

from .vision_features import ART_SZ, art_feature


ROWS, COLS = 10, 12
REFERENCE_SIZE = (1920, 1080)
COLUMNS = tuple(round(886 + 51.5 * c) for c in range(COLS + 1))
ROWS_Y = tuple(round(290 + 51.5 * r) for r in range(ROWS + 1))
ART_SCALES = tuple(np.arange(0.60, 1.12, 0.05))
MIN_ART_SCORE = 0.72


def _normalize(image):
    width, height = image.size
    fit_width = min(width, height * 16 / 9)
    fit_height = min(height, width * 9 / 16)
    return image.convert("RGB").resize(
        REFERENCE_SIZE, Image.Resampling.BILINEAR,
        box=((width - fit_width) / 2, (height - fit_height) / 2,
             (width + fit_width) / 2, (height + fit_height) / 2),
    )


def _rectangle(r, c, w, h):
    return frozenset((row, col) for row in range(r, r + h) for col in range(c, c + w))


def _components(gray, occupied):
    remaining = set(occupied)
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        pending = [first]
        component = {first}
        while pending:
            r, c = pending.pop()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (nr, nc) not in remaining:
                    continue
                if nr == r:
                    x = COLUMNS[max(c, nc)]
                    stripe = gray[ROWS_Y[r] + 9:ROWS_Y[r + 1] - 9, x - 4:x + 5]
                else:
                    y = ROWS_Y[max(r, nr)]
                    stripe = gray[y - 4:y + 5, COLUMNS[c] + 9:COLUMNS[c + 1] - 9].T
                if np.percentile(stripe, 65, axis=0).min() >= 36:
                    remaining.remove((nr, nc))
                    component.add((nr, nc))
                    pending.append((nr, nc))
        yield frozenset(component)


@dataclass
class _Item:
    cells: frozenset
    r: int
    c: int
    w: int
    h: int
    catalog: dict | None = None
    score: float | None = None
    margin: float | None = None
    tentative: dict | None = None

    @property
    def value(self):
        return self.catalog["value"] if self.catalog else None


class SettlementBoardReader:
    def __init__(self, templates):
        by_shape = defaultdict(list)
        for (rarity, w, h), cards in templates.cards.items():
            by_shape[w, h].extend(dict(card, rarity=rarity) for card in cards)
        self.by_shape = {
            shape: (cards, np.stack([card["vec"] for card in cards]))
            for shape, cards in by_shape.items() if cards
        }

    def _recognize(self, image, cells):
        r, r_end = min(row for row, _ in cells), max(row for row, _ in cells) + 1
        c, c_end = min(col for _, col in cells), max(col for _, col in cells) + 1
        w, h = c_end - c, r_end - r
        item = _Item(cells, r, c, w, h)
        if len(cells) != w * h or (w, h) not in self.by_shape:
            return item
        cards, templates = self.by_shape[w, h]
        x1, x2 = COLUMNS[c], COLUMNS[c_end]
        y1, y2 = ROWS_Y[r], ROWS_Y[r_end]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = min(x2 - x1, y2 - y1)
        features = []
        for scale in ART_SCALES:
            half = side * scale / 2
            art = image.crop((cx - half, cy - half, cx + half, cy + half))
            features.append(art_feature(np.asarray(art.resize((ART_SZ, ART_SZ)))))
        scores = (np.stack(features) @ templates.T).max(axis=0)
        best = int(scores.argmax())
        item.score = float(scores[best])
        if len(scores) > 1:
            item.margin = item.score - float(np.partition(scores, -2)[-2])
        if item.score >= MIN_ART_SCORE:
            item.catalog = cards[best]
        elif item.score >= 0.62 and item.margin is not None and item.margin >= 0.06:
            item.tentative = cards[best]
        return item

    def _match_layout(self, occupied, recognize):
        """Repair weak grid seams only using rectangles backed by artwork."""
        choices = defaultdict(list)
        for r, c in sorted(occupied):
            for w, h in self.by_shape:
                if r + h > ROWS or c + w > COLS:
                    continue
                cells = _rectangle(r, c, w, h)
                if not cells <= occupied:
                    continue
                item = recognize(cells)
                if item.catalog:
                    for cell in cells:
                        choices[cell].append(item)
        if occupied - choices.keys():
            return ()

        visited = 0

        @lru_cache(maxsize=None)
        def cover(remaining):
            nonlocal visited
            visited += 1
            if not remaining:
                return 0.0, ()
            if visited > 4000:
                return float("-inf"), ()
            cell = min(sorted(remaining), key=lambda xy: sum(
                item.cells <= remaining for item in choices[xy]
            ))
            best_score, best_items = float("-inf"), ()
            for item in choices[cell]:
                if item.cells <= remaining:
                    score, rest = cover(remaining - item.cells)
                    score += item.score * len(item.cells)
                    if score > best_score:
                        best_score, best_items = score, (item, *rest)
            return best_score, best_items

        return cover(occupied)[1]

    def read(self, image, box_value):
        image = _normalize(image)
        gray = np.asarray(image.convert("L"))
        occupied = frozenset(
            (r, c) for r in range(ROWS) for c in range(COLS)
            if np.percentile(
                gray[ROWS_Y[r] + 6:ROWS_Y[r + 1] - 6, COLUMNS[c] + 6:COLUMNS[c + 1] - 6], 92
            ) >= 45
        )
        if not occupied:
            return _board_record((), box_value)

        @lru_cache(maxsize=None)
        def recognize(cells):
            return self._recognize(image, cells)

        items = [recognize(cells) for cells in _components(gray, occupied)]
        board = _board_record(items, box_value)
        if board["status"] != "complete":
            # Promote a single weaker template only when every price reconciles.
            uncertain = [item for item in items if not item.catalog]
            if len(uncertain) == 1 and uncertain[0].tentative:
                tentative = uncertain[0]
                candidate = _board_record(
                    [replace(item, catalog=item.tentative) if item is tentative else item for item in items],
                    box_value,
                )
                if candidate["status"] == "complete":
                    return candidate
            repaired = self._match_layout(occupied, recognize)
            if repaired:
                candidate = _board_record(repaired, box_value)
                if candidate["status"] == "complete" or candidate["matched_cells"] > board["matched_cells"]:
                    return candidate
        return board


def _board_record(items, box_value):
    grid = [[None] * COLS for _ in range(ROWS)]
    records = []
    for item_id, item in enumerate(sorted(items, key=lambda item: (item.r, item.c)), 1):
        positions = sorted(item.cells)
        for r, c in positions:
            grid[r][c] = item_id
        catalog = item.catalog or {}
        records.append({
            "id": item_id, "r": item.r, "c": item.c, "w": item.w, "h": item.h,
            "cells": len(positions), "positions": [list(point) for point in positions],
            "rarity": catalog.get("rarity"), "category": catalog.get("type"),
            "exact_idx": catalog.get("idx"), "exact_value": item.value,
            "match_score": round(item.score, 4) if item.score is not None else None,
            "match_margin": round(item.margin, 4) if item.margin is not None else None,
        })
    matched = [item for item in items if item.catalog]
    value_sum = sum(item.value for item in matched)
    return {
        "schema_version": 1,
        "status": (
            "unavailable" if not items else
            "complete" if len(matched) == len(items) and value_sum == box_value else "partial"
        ),
        "rows": ROWS, "cols": COLS, "grid": grid, "items": records,
        "occupied_cells": sum(item["cells"] for item in records),
        "matched_cells": sum(len(item.cells) for item in matched),
        "matched_items": len(matched), "matched_value": value_sum,
        "box_value": box_value, "value_difference": value_sum - box_value if box_value is not None else None,
        "value_source": "catalog",
    }


def unavailable_board(box_value):
    return _board_record((), box_value)
