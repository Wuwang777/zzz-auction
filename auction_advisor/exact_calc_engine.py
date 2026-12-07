"""Adapter connecting ValuationEngine to the exact combinatorial calculator engine.

Delegates directly to `auction_advisor.calc_exact`:
  - Valuation & final quote:
      `calculator_model.state_for`
      -> `calculator_model.valuation` + `calculator_model.price_distribution`
         (+ bounded `calculator_live.solve_board` fallback)
      -> `calculator_model.final_quote`
  - Personal clue shopping (`buy`) & clue auction (`clue_bid`):
      `calculator_model.offers_for` (exact 121-clue `marginal_outcome` + `sequence_returns`
      using `calculator-{entry}.npz` and `clue-order-{entry}.npz`).
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import settings as build_config, tier_rules
from .agents import AGENT_SKILL_IDS, ELLEN_COLLECTION_CAT, NANGONG_PRECIOUS_CATS
from .calc_exact import calculator_live as cl
from .calc_exact import calculator_model as cm
from .calc_exact import calculator_space as cs
from .calc_exact.calculator_groups import BoardInfeasible
from .calc_exact.calculator_rooms import ROOMS, USUAL_TOP, red_count_weight, tail_weight
from .calc_exact.clue_rules import CATEGORIES, GRADES, rule as parse_clue_rule
from .clues import parse_text_clues


AGENT_TO_CALC_ROLE: Dict[str, str] = {
    "nicole": "妮可",
    "miyabi": "雅",
    "ellen": "艾莲",
    "vivian": "薇薇安",
    "ye_shunguang": "叶瞬光",
    "severian": "赛维里安",
    "pelois": "佩洛伊斯",
    "remiel": "蕾米埃尔",
    "wanzhou": "挽昼",
    "kafka": "卡芙卡",
    "fioni": "菲欧妮",
    "nangong_yu": "南宫羽",
}


# Re-export exact functions for unit tests & diagnostics
final_value_weights = cm.final_value_weights
weighted_quantiles = cm.weighted_quantiles


def default_weights_path():
    return cm.ROOT / "calculator-50000.npz"


def value_weight(values: np.ndarray, entry: int) -> np.ndarray:
    """room_priors.value_weight (kept for compatibility/tests)."""
    bands = {50000: (1_000_000.0, 7_000_000.0), 100000: (3_000_000.0, 10_000_000.0)}
    arr = np.asarray(values, dtype=np.float64)
    if entry not in bands:
        return np.ones_like(arr, dtype=np.float64)
    lo, hi = bands[entry]
    dist = np.maximum(np.maximum(0.0, lo - arr) / (0.3 * lo), np.maximum(0.0, arr - hi) / (0.2 * hi))
    return 0.06 + 0.94 * np.exp(-0.5 * (dist ** 2))


def load_item_weights(_path_str: Optional[str] = None) -> Dict[str, Dict[int, float]]:
    """Return exact 355-item empirical weights directly from calculator-50000/100000.npz."""
    w50 = cm.catalog_weights(50000)
    w100 = cm.catalog_weights(100000)
    return {
        "mid": {i: float(w50[i]) for i in range(len(w50))},
        "vip": {i: float(w100[i]) for i in range(len(w100))},
    }


def _clean_offer_text(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip().replace("，", ",").replace("：", ":").replace(" ", "")
    s = re.sub(r"^[\d,\.]+(?:已达上限)?", "", s)
    s = re.sub(r"^[口□■•·●○包个公竞抢拍人共线素索:]+", "", s)
    s = re.sub(r"^(?:公共|个人|竞拍|抢拍)线索:?", "", s)
    s = s.replace("乙级", "Z级").replace("2级", "Z级").replace("日3级", "B级").replace("已级", "C级")
    s = s.replace("服饰日用", "日用服饰")
    s = re.sub(r"轮[廊屑摩]", "轮廓", s)
    s = s.replace("信惠", "信息").replace("品质与类信息", "品质与品类信息")
    s = re.sub(r"完整信(?!息)", "完整信息", s)
    s = s.replace("品装", "品类").replace("品质类", "品质和品类")
    return s


def _canon_clue(raw: str) -> str:
    s = _clean_offer_text(raw)
    s = s.replace("{0}", "").replace("？", "").replace("?", "")
    s = re.sub(r"为[\d,\.]+(?:件|格)?$", "为", s)
    s = re.sub(r"为[ZSABC]级?$", "为", s)
    s = re.sub(r"[。.,，:：；;\s]+", "", s)
    s = s.replace("品类下全部", "类").replace("品类下所有", "类")
    s = s.replace("该品类的所有藏品", "所选品类全部藏品").replace("该品类全部藏品", "所选品类全部藏品")
    s = s.replace("全部藏品", "藏品").replace("所有藏品", "藏品")
    s = s.replace("的品质与品类信息", "的品质和品类").replace("品质与品类", "品质和品类")
    s = s.replace("的品质与轮廓", "的轮廓和品质").replace("的轮廓与品质", "的轮廓和品质")
    s = s.replace("的品质和轮廓", "的轮廓和品质")
    s = s.replace("的品质、品类和轮廓", "的轮廓品质和品类").replace("的轮廓、品质和品类", "的轮廓品质和品类")
    s = s.replace("的轮廓和品类", "的轮廓品类").replace("的品类和轮廓", "的轮廓品类")
    s = s.replace("、", "")
    return s


@lru_cache(maxsize=1)
def _clue_canon_table() -> Dict[str, int]:
    return {_canon_clue(txt): int(cid) for cid, txt in cm.TEXT.items()}


@lru_cache(maxsize=512)
def match_clue_cid(raw_text: str) -> Optional[int]:
    """Map OCR clue text onto its exact 121-clue ID in auction-data-3.4.json."""
    if not raw_text:
        return None
    table = _clue_canon_table()
    c = _canon_clue(raw_text)
    if not c:
        return None
    if c in table:
        return table[c]
    digits = re.findall(r"\d+", c)
    grades = re.findall(r"[ZSABC]", c)
    best_cid: Optional[int] = None
    best_score = 0.0
    for key, cid in table.items():
        if re.findall(r"\d+", key) != digits:
            continue
        if re.findall(r"[ZSABC]", key) != grades:
            continue
        common = sum(1 for ch in c if ch in key) + sum(1 for ch in key if ch in c)
        score = common / max(1, len(c) + len(key))
        if score > best_score:
            best_score = score
            best_cid = cid
    return best_cid if best_score >= 0.84 else None


@lru_cache(maxsize=1)
def _calc_items_by_signature() -> Dict[Tuple[str, str, int, int, int], List[int]]:
    by_sig: Dict[Tuple[str, str, int, int, int], List[int]] = defaultdict(list)
    for item in cm.ITEMS:
        sig = (item["q"], item["cat"], int(item["price"]), int(item["w"]), int(item["h"]))
        by_sig[sig].append(int(item["id"]))
    return dict(by_sig)


def _catalog_idx_to_calc_id_map(engine) -> Dict[int, int]:
    cached = getattr(engine, "_calc_exact_id_map", None)
    if cached is not None:
        return cached
    by_sig = {k: list(v) for k, v in _calc_items_by_signature().items()}
    mapping: Dict[int, int] = {}
    for it in engine.all_items:
        idx = it.get("idx")
        if idx is None:
            continue
        sig = (it["rarity"], it["type"], int(it["value"]), int(it["w"]), int(it["h"]))
        bucket = by_sig.get(sig)
        if bucket:
            mapping[int(idx)] = bucket.pop(0)
    setattr(engine, "_calc_exact_id_map", mapping)
    return mapping


def _resolve_calc_item_id(it: dict, idx_map: Dict[int, int]) -> int:
    ex_idx = it.get("exact_idx")
    if ex_idx is not None and int(ex_idx) in idx_map:
        return idx_map[int(ex_idx)]
    ex_val = it.get("exact_value")
    if ex_val is None:
        return 0
    r = it.get("rarity") or ""
    cat = it.get("category") or ""
    w, h = int(it.get("w") or 0), int(it.get("h") or 0)
    dashed = bool(it.get("dashed"))
    cands = []
    for item in cm.ITEMS:
        if int(item["price"]) != int(ex_val):
            continue
        if r and r in GRADES and item["q"] != r:
            continue
        if cat and cat in CATEGORIES and item["cat"] != cat:
            continue
        if not dashed and w > 0 and h > 0 and (int(item["w"]) != w or int(item["h"]) != h):
            continue
        cands.append(int(item["id"]))
    if len(cands) == 1:
        return cands[0]
    if cands:
        return cands[0]
    # Relax shape if OCR slightly misread
    for item in cm.ITEMS:
        if int(item["price"]) == int(ex_val) and (not r or r not in GRADES or item["q"] == r):
            return int(item["id"])
    return 0


def _build_marks_and_stats(
    engine,
    state: dict,
    text_clues: Sequence[str],
    agent_mode: str,
    eff_round: int,
) -> Tuple[List[dict], List[dict], dict, int, int, Optional[int]]:
    board = state["board"]
    items = board["items"]
    facts = parse_text_clues(text_clues)
    facts.setdefault("cat_count", {})
    agent_skill = state.get("agent_skill") or {}

    if agent_mode == "kafka" and agent_skill.get("z_count") is not None:
        facts["rarity_count"].setdefault("Z", int(agent_skill["z_count"]))
        facts["z_count"] = facts["rarity_count"]["Z"]
    if agent_mode == "ellen" and agent_skill.get("collection_count") is not None:
        facts["cat_count"][ELLEN_COLLECTION_CAT] = int(agent_skill["collection_count"])
    if agent_mode == "ye_shunguang" and agent_skill.get("revealed_cats"):
        facts["known_ro_cats"].update(c for c in agent_skill["revealed_cats"] if c in CATEGORIES)
    if agent_mode == "nicole" and agent_skill.get("revealed_rc_cats"):
        facts["known_rc_cats"].update(c for c in agent_skill["revealed_rc_cats"] if c in CATEGORIES)

    idx_map = _catalog_idx_to_calc_id_map(engine)
    rows = 10
    marks: List[dict] = []
    max_y = 0
    for it in items:
        # calculator_space uses 1-based grid coordinates: x in 1..12, y in 1..rows
        x = int(it["c"]) + 1
        y = int(it["r"]) + 1
        w = int(it["w"])
        h = int(it["h"])
        dashed = bool(it.get("dashed"))
        q = it["rarity"] if (it.get("rarity") and it["rarity"] in GRADES) else ""
        cat = it.get("category") or ""
        item_id = _resolve_calc_item_id(it, idx_map)
        excluded_cats: Tuple[str, ...] = ()
        if not dashed and not q and not cat:
            if agent_mode == "nangong_yu" and eff_round >= 1:
                excluded_cats = tuple(sorted(set(CATEGORIES) - set(NANGONG_PRECIOUS_CATS)))
            elif agent_mode == "ellen" and eff_round >= 2:
                excluded_cats = tuple(sorted(set(CATEGORIES) - {ELLEN_COLLECTION_CAT}))
        m = {
            "owner": "1P",
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "q": q,
            "cat": cat,
            "id": item_id,
            "dashed": dashed,
        }
        if excluded_cats:
            m["excluded_cats"] = excluded_cats
        marks.append(m)
        max_y = max(max_y, y + (1 if dashed else h) - 1)

    marks = cm.usable_marks(marks)
    dark_tail = max(0, rows - max_y) if max_y > 0 else 0
    # Dark cells in 1-based grid coordinates; the game-side calculator keeps the same set
    # and only uses it for Miyabi R3+ gap constraints and closed-bottom pockets.
    dark_cells = {
        (int(col) + 1, int(row) + 1)
        for row, col in (board.get("dark_cells") or ())
    }

    # Build stats list in exact calculator_model format
    stats: List[dict] = []
    def _add_stat(scope: str, kind: str, value: float):
        stats.append({"owner": "1P", "scope": scope, "kind": kind, "value": value})

    for r, n in facts["rarity_count"].items():
        if r in GRADES and n is not None:
            _add_stat(r, "件数", int(n))
    for r, c in facts["rarity_cells"].items():
        if r in GRADES and c is not None:
            _add_stat(r, "占格", int(c))
    for r, t in facts["rarity_total"].items():
        if r in GRADES and t is not None:
            _add_stat(r, "总价", int(t))
    for r, (avg_v, _) in facts["rarity_avg_info"].items():
        if r in GRADES and avg_v:
            _add_stat(r, "单件均价", float(avg_v))

    for cat, n in facts["cat_count"].items():
        if cat in CATEGORIES and n is not None:
            _add_stat(cat, "件数", int(n))
    for cat, t in facts["cat_total"].items():
        if cat in CATEGORIES and t is not None:
            _add_stat(cat, "总价", int(t))
    for cat, (avg_v, _) in facts["cat_avg_info"].items():
        if cat in CATEGORIES and avg_v:
            _add_stat(cat, "单件均价", float(avg_v))

    for k_c, (avg_v, _) in facts["size_avg_info"].items():
        if avg_v:
            _add_stat(f"{int(k_c)}格", "单件均价", float(avg_v))

    if facts["all_cell_avg"] is not None:
        avg_f, _ = facts.get("all_cell_avg_info") or (float(facts["all_cell_avg"]), False)
        if 3000.0 <= avg_f <= 300000.0:
            _add_stat("全部", "每格均价", float(avg_f))
    if facts["total_item_count"] is not None:
        _add_stat("全部", "件数", int(facts["total_item_count"]))
    if facts["max_rarity"] and facts["max_rarity"] in GRADES:
        _add_stat("全部", "最高品质", GRADES.index(facts["max_rarity"]))
    if facts["top_rarity_cells"] is not None:
        _add_stat("全部", "最高品质单件占格", int(facts["top_rarity_cells"]))
    for v in sorted(facts["top_rar_values"]):
        _add_stat("全部", "最高品质单价", int(v))
    for v in facts["big_item_vals"]:
        _add_stat("全部", "占格最多单价", int(v))

    # Role & clue zero-hidden-count constraints ({scope}/隐藏件数 = 0)
    zero_hidden_scopes = set()
    if agent_mode == "miyabi":
        for r in GRADES[: min(3, max(0, eff_round))]:
            zero_hidden_scopes.add(r)
    if agent_mode == "nangong_yu" and eff_round >= 1:
        zero_hidden_scopes.update(NANGONG_PRECIOUS_CATS)
        facts["cat_outline_cats"].update(NANGONG_PRECIOUS_CATS)
    if agent_mode == "ellen" and eff_round >= 2:
        zero_hidden_scopes.add(ELLEN_COLLECTION_CAT)
        facts["cat_outline_cats"].add(ELLEN_COLLECTION_CAT)
        if eff_round >= 3:
            facts["known_rc_cats"].add(ELLEN_COLLECTION_CAT)
    zero_hidden_scopes.update(facts["full_cats"])
    zero_hidden_scopes.update(facts["known_rc_cats"])
    zero_hidden_scopes.update(facts["known_ro_cats"])
    zero_hidden_scopes.update(facts["cat_outline_cats"])
    zero_hidden_scopes.update(facts["rar_outlines_shown"])

    for scope in sorted(zero_hidden_scopes):
        _add_stat(scope, "隐藏件数", 0)

    covered_count: Optional[int] = None
    if facts["all_outlines_shown"] or (agent_mode == "remiel" and eff_round >= 4 and marks):
        covered_count = len(marks)

    # Exact auction_calculator.py preprocessing:
    # 1. with_peak_counts turns peak-grade clues into exact bounds
    stats = cm.with_peak_counts(stats)
    # 2. Miyabi R3+: miyabi_outlines + miyabi_gaps (金红/占格, 金红/件数)
    if agent_mode == "miyabi" and eff_round >= 3 and marks:
        marks = cs.miyabi_outlines(marks)
        excluded_sz = {
            f["scope"]
            for f in stats
            if f.get("kind") == "件数"
            and f.get("scope") in ("S", "Z")
            and float(f.get("upper", f["value"])) == sum(1 for m in marks if m.get("q") == f["scope"])
        }
        allowed_sz = [g for g in ("S", "Z") if g not in excluded_sz]
        gap_facts, _gap_notes = cs.miyabi_gaps(
            marks, rows, dark_cells, allowed_sz, stats, covered_count
        )
        if gap_facts:
            stats = [*stats, *gap_facts]
    # 3. Resolve deterministic outline grades
    marks = [cm.resolve_outline_grade(m) for m in marks]

    return marks, stats, facts, rows, dark_tail, covered_count, dark_cells


def _build_reconciled_state(
    stats: List[dict],
    marks: List[dict],
    rows: int,
    reference: Optional[Tuple[int, int]],
    entry: int,
    dark_tail: int,
    eff_round: int,
    role_name: str,
    covered_count: Optional[int],
    dark_cells: Tuple[Tuple[int, int], ...] = (),
) -> Tuple[cm.WarehouseState, bool]:
    """Build WarehouseState and reconcile OCR conflicts cleanly if bounds() is infeasible."""
    st = cm.state_for(
        stats, marks, rows, reference=reference, entry=entry,
        dark_tail=dark_tail, turn=eff_round, role=role_name,
        dark_cells=dark_cells, covered_count=covered_count,
    )
    physical = cm.with_outlines(st.facts, st.space)
    if cm.bounds(st.tiles, physical, rows, st.space.free_caps if st.space else (), check_only=True) is not None:
        return st, False

    # Reconcile step 1: drop zero-hidden constraints if OCR missed an item outline
    non_hidden = [s for s in stats if s["kind"] != "隐藏件数"]
    st2 = cm.state_for(
        non_hidden, marks, rows, reference=reference, entry=entry,
        dark_tail=dark_tail, turn=eff_round, role=role_name,
        covered_count=None,
    )
    phys2 = cm.with_outlines(st2.facts, st2.space)
    if cm.bounds(st2.tiles, phys2, rows, st2.space.free_caps if st2.space else (), check_only=True) is not None:
        return st2, True

    # Reconcile step 2: keep maximal consistent subset of stats (most recent/reliable first)
    kept: List[dict] = []
    for s in non_hidden:
        trial = cm.state_for(
            kept + [s], marks, rows, reference=reference, entry=entry,
            dark_tail=dark_tail, turn=eff_round, role=role_name,
        )
        tp = cm.with_outlines(trial.facts, trial.space)
        if cm.bounds(trial.tiles, tp, rows, trial.space.free_caps if trial.space else (), check_only=True) is not None:
            kept.append(s)
    st3 = cm.state_for(
        kept, marks, rows, reference=reference, entry=entry,
        dark_tail=dark_tail, turn=eff_round, role=role_name,
    )
    return st3, True


def _band_from(samples, dist, fallback=None):
    """PriceDistribution 只有 mean/bins，P10~P90 一律按样本权重重算。"""
    if samples is not None:
        values, weights = samples[0], samples[1]
        if len(values):
            q10, q90 = cm.weighted_quantiles(values, weights, [0.1, 0.9])
            return (float(q10), float(q90))
    if fallback is not None:
        return fallback
    mean = float(dist.mean) if dist is not None else 0.0
    return (mean, mean)


def _distribution_quantiles(dist: Optional[cm.PriceDistribution], samples, interval, center: float):
    if samples is not None:
        vals, ws = samples[0], samples[1]
        if len(vals) > 0 and float(np.sum(ws)) > 0:
            ws = np.asarray(ws, dtype=np.float64)
            ws = ws / float(ws.sum())
            vals = np.asarray(vals, dtype=np.float64)
            qs = weighted_quantiles(vals, ws, (0.10, 0.15, 0.25, 0.50, 0.75, 0.90))
            mean = float(ws @ vals)
            std = math.sqrt(max(0.0, float(ws @ ((vals - mean) ** 2))))
            ess = 1.0 / max(1e-12, float(ws @ ws))
            return mean, float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]), float(qs[5]), std, ess
    if dist is not None:
        mean = float(dist.mean)
        bins = tuple(getattr(dist, "bins", ()) or ())
        if bins:
            mids = np.array([(float(b[0]) + float(b[1])) / 2.0 for b in bins], dtype=np.float64)
            mass = np.array([float(b[2]) for b in bins], dtype=np.float64)
            if float(mass.sum()) > 0:
                p10, p50, p90 = (
                    float(v) for v in cm.weighted_quantiles(mids, mass, [0.1, 0.5, 0.9])
                )
            else:
                p10 = p50 = p90 = mean
        else:
            p10 = p50 = p90 = mean
        p15 = p10 + 0.125 * max(0.0, p50 - p10)
        p25 = p10 + 0.375 * max(0.0, p50 - p10)
        p75 = p50 + 0.625 * max(0.0, p90 - p50)
        std = max(0.0, (p90 - p10) / 2.563)
        ess = float(dist.effective_samples or 0.0)
        return mean, p10, p15, p25, p50, p75, p90, std, ess
    lo = float(interval[0]) if interval and interval[0] is not None else float(center)
    hi = float(interval[1]) if interval and interval[1] is not None else float(center)
    if hi < lo:
        hi = lo
    p50 = float(center)
    p15 = lo + 0.15 * (hi - lo)
    p25 = lo + 0.25 * (hi - lo)
    p75 = lo + 0.75 * (hi - lo)
    std = max(0.0, (hi - lo) / 2.563)
    return float(center), lo, p15, p25, p50, p75, hi, std, 0.0


_SOLVE_CACHE: Dict[tuple, Any] = {}
_SOLVE_CACHE_MAX = 256


def _state_solve_key(calc_state: cm.WarehouseState, solve_budget_s: float) -> tuple:
    sp = calc_state.space
    sp_key = (
        sp.anchors,
        sp.right_edges,
        sp.free_caps,
        sp.covered_count,
        cm.packing_footprint(calc_state),
        sp.bottom_history,
    ) if sp is not None else None
    return (
        calc_state.entry,
        calc_state.tiles,
        calc_state.facts,
        calc_state.floors,
        calc_state.rows,
        calc_state.reference[0] if calc_state.reference else None,
        sp_key,
        round(float(solve_budget_s), 2),
    )


def _run_solve_board_cached(
    calc_state: cm.WarehouseState,
    limits: Optional[Tuple[int, Optional[int]]],
    solve_budget_s: float,
) -> cl.SearchResult:
    key = _state_solve_key(calc_state, solve_budget_s)
    cached = _SOLVE_CACHE.get(key)
    if cached is not None:
        return cached
    # calculator_live.sample_board uses `end - 0.2` for partial_trials and `remaining < 0.35` for
    # grouped_price_draws, so budget must be > 0.55s to execute both phases when needed.
    budget = max(0.65, float(solve_budget_s))
    job = cl.BoardSearch(limits, time.monotonic() + budget)
    try:
        cl.solve_board(calc_state, job)
    except (cl.SearchStopped, TimeoutError, BoardInfeasible):
        pass
    res = job.current()
    if len(_SOLVE_CACHE) >= _SOLVE_CACHE_MAX:
        _SOLVE_CACHE.clear()
    _SOLVE_CACHE[key] = res
    return res


def evaluate_exact_calc(
    engine,
    state: dict,
    text_clues=None,
    *,
    agent_mode: str = "miyabi",
    max_round: int = 0,
    tier: str = "mid",
    risk_mode: str = "conservative",
) -> Optional[dict]:
    """Run the exact combinatorial valuation & final_quote pipeline."""
    board = state.get("board")
    if not board:
        return None

    inferred = tier_rules.infer_tier_from_state(state)
    eff_tier = "mid" if build_config.MID_ONLY else (inferred or tier or "mid")
    rule = engine.get_tier_rule(eff_tier)
    entry = 50000 if eff_tier == "mid" else 100000
    cfg = getattr(engine.strategy, "exact_calc", None) or {}
    solve_budget_s = float(cfg.get("solve_budget_s", 1.5))

    cur_r = state.get("round_num") or state.get("round") or 0
    eff_round = max(cur_r if cur_r <= 4 else 0, max_round or 0)
    if eff_round == 0:
        eff_round = 3 if any(it["rarity"] == "A" for it in board["items"]) else 1

    role_name = AGENT_TO_CALC_ROLE.get(agent_mode, "")
    marks, stats, facts, rows, dark_tail, covered_count, dark_cells = _build_marks_and_stats(
        engine, state, text_clues or (), agent_mode, eff_round
    )

    est_low = state.get("est_low")
    est_high = state.get("est_high")
    reference: Optional[Tuple[int, int]] = None
    if est_low and est_high and int(est_high) >= int(est_low) > 0:
        reference = (int(est_low), int(est_high))
    elif est_low and int(est_low) > 0:
        reference = (int(est_low), max(int(est_low), int(USUAL_TOP.get(entry, 12_000_000))))

    calc_state, reconciled = _build_reconciled_state(
        stats, marks, rows, reference, entry, dark_tail, eff_round, role_name,
        covered_count, dark_cells,
    )

    # Exact auction_calculator.py step: narrow dashed/partial items using geometry + item_weight
    if marks and any(m.get("dashed") for m in marks):
        try:
            item_w = cm.bank(cm.sample_key(calc_state))["item_weight"]
            refined_marks, positions = cs.partial_candidates(
                marks, rows, role_name, eff_round, stats, item_w
            )
            if positions:
                marks = refined_marks
                calc_state, reconciled = _build_reconciled_state(
                    stats, marks, rows, reference, entry, dark_tail, eff_round, role_name,
                    covered_count, dark_cells,
                )
        except Exception:
            pass

    # Match auction_calculator.py: always call valuation(preview=True) first to get HiGHS limits
    # without unbounded blocking, then dispatch grid_totals / price_distribution / solve_board.
    use_preview = calc_state.turn >= 2
    caption, interval, limits = cm.valuation(calc_state, preview=use_preview)
    dist = None
    samples = None
    pairs = cm.grid_totals(calc_state) if interval else None

    if pairs:
        gv, gw = cm.grid_candidate_weights(calc_state, pairs)
        gv = np.asarray(gv, dtype=np.float64)
        gw = np.asarray(gw, dtype=np.float64)
        if len(gv) > 0 and len(gw) == len(gv):
            samples = (gv, gw, None)
            dist = cm.current_distribution(gv, gw, "全箱格均速算", limits)
            interval = _band_from(samples, dist)
            caption = "全箱格均速算"
    elif calc_state.space and limits and caption not in ("已读线索冲突", "线索已确定"):
        prior = cm.price_distribution(calc_state, prior_only=True) if calc_state.turn < 2 else None
        if prior is not None:
            dist = prior
            samples = cm.price_samples(calc_state)
            interval = _band_from(samples, dist)
        elif solve_budget_s > 0:
            res = _run_solve_board_cached(calc_state, limits, solve_budget_s)
            if res.distribution is not None:
                dist = res.distribution
                samples = res.samples
                interval = res.band or _band_from(samples, dist)
    elif not use_preview and caption not in ("已读线索冲突", "线索已确定"):
        dist = cm.price_distribution(calc_state, prior_only=False)
        if dist is not None:
            samples = cm.price_samples(calc_state)
            interval = _band_from(samples, dist)

    quick_val = None
    if dist is None and caption != "已读线索冲突":
        try:
            quick_val = cm.quick_board_value(calc_state)
        except Exception:
            quick_val = None

    if dist is not None:
        raw_center = float(dist.mean)
    elif quick_val is not None:
        raw_center = float(quick_val)
    elif interval is not None:
        raw_center = float(cm.forecast_center(interval, caption))
    else:
        raw_center = float(rule.ref_box_ev)
        interval = (round(raw_center * 0.6), round(raw_center * 1.4))

    if interval is None:
        interval = (round(raw_center), round(raw_center))

    mean, p10, p15, p25, p50, p75, p90, box_std, ess = _distribution_quantiles(
        dist, samples, interval, raw_center
    )
    projected_center = float(cm.forecast_center(interval, caption, mean))

    # Exact final_quote from calculator_model.py
    detected_step = state.get("bid_step") or 0
    step = detected_step if detected_step > 0 else rule.bid_step
    spent_now = float(state.get("spent") or 0)
    costs = float(rule.entry_fee) + spent_now

    final_ctrl = {
        "step": step,
        "highest": max(state.get("bids") or [], default=0) or None,
        "leading": bool(state.get("is_leading")),
        "seconds": state.get("timer"),
        "left": 1 if state.get("final_can_raise", True) else 0,
    }
    fq = cm.final_quote(interval, caption, entry, final_ctrl, int(round(spent_now)), None, projected_center)

    # Map risk_mode to exact quote style:
    #   conservative -> min(projected_center, p25) - costs - 1
    #   neutral      -> projected_center - costs (预估仓位 - 已投资)
    #   aggressive   -> max(projected_center, p50) - costs
    if risk_mode == "neutral":
        raw_cap = max(0.0, projected_center - costs)
    elif risk_mode == "aggressive":
        target_val = max(projected_center, p50)
        raw_cap = max(0.0, target_val - costs)
    else:
        target_val = min(projected_center, p25)
        raw_cap = max(0.0, target_val - costs - 1.0)
    confirmed = float(cm.confirmed_value(calc_state.tiles, calc_state.facts))
    if limits and limits[0] is not None:
        confirmed = max(confirmed, float(limits[0]))
    if confirmed > costs:
        raw_cap = max(raw_cap, confirmed - costs - 1.0)
    max_bid = rule.snap_max_bid(raw_cap, detected_step=detected_step)

    # Visible/unknown split for UI display
    ev_rev = sum(cm.visible_estimate(t, cm.sample_key(calc_state)) for t in calc_state.tiles)
    ev_unk = max(0.0, projected_center - ev_rev)
    space_info = cm.space_estimate(calc_state)
    eff_unk = 0.0
    if space_info is not None:
        cap_cells, used_cells, hidden, empty_rng = space_info
        if hidden is not None and hidden[1] == 0:
            # 全部轮廓已知（如雅 R3+ 显示 S/Z 轮廓、蕾米埃尔 R4 全场可见）：
            # 剩余暗格藏品数压到 0，界面上没有「未见藏品」。
            eff_unk = 0.0
            known_ratio = 1.0
        else:
            est_occ = max(used_cells, cap_cells - 0.5 * (empty_rng[0] + empty_rng[1]))
            eff_unk = max(0.0, est_occ - used_cells)
            known_ratio = max(0.0, min(1.0, used_cells / max(1.0, est_occ)))
    else:
        eff_unk = float(board["unknown_cells"])
        known_ratio = max(0.0, min(1.0, board["revealed_cells"] / 120.0))

    colored_counts: Dict[str, int] = defaultdict(int)
    exact_cnt = 0
    for it in board["items"]:
        colored_counts[it["rarity"]] += 1
        if it.get("exact_value") is not None:
            exact_cnt += 1
    implicit_exact_cnt = sum(
        1 for t in calc_state.tiles if not t[-1] and len({cm.ITEMS[i]["price"] for i in cm.tile_indices(t)}) == 1
    )

    is_exact = interval[0] == interval[1]
    uncertainty = 0.0 if is_exact else max(0.04, min(1.0, (p75 - p25) / max(1.0, projected_center)))

    notes: List[str] = [f"{caption}({p10 / 10000:.0f}~{p90 / 10000:.0f}万)"]
    if fq.conservative is not None:
        notes.append(f"下沿不亏≤{fq.conservative / 10000:.0f}万")
    if fq.recovery is not None:
        notes.append(f"落拍回本≥{fq.recovery / 10000:.0f}万")
    if reconciled:
        notes.append("已排冲突线索")

    clue_impacts: List[str] = [
        f"精确组合引擎[{caption}] 中心 {projected_center / 10000:.1f}万 | P10~P90 {p10 / 10000:.0f}~{p90 / 10000:.0f}万 | 可证下限 {confirmed / 10000:.0f}万"
    ]
    if fq.recovery is not None:
        clue_impacts.append(f"落拍回本成交价 ≥ {fq.recovery:,} | 下沿保本上限 {fq.conservative or 0:,}")

    dark_components = dict(
        policy="calc_exact_port",
        caption=caption,
        reliability_source=(dist.reliability_source if dist is not None else ""),
        estimated_occupied_cells=round(eff_unk, 1),
        residual_cells=round(eff_unk, 1),
        residual_cell_value=round(ev_unk / max(1.0, eff_unk)) if eff_unk > 0 else 0,
        clue_value=0,
        priced_rarities=None,
        raw_mean=round(mean),
        confirmed_value=round(confirmed),
        p10=round(p10),
        p25=round(p25),
        p50=round(p50),
        p75=round(p75),
        p90=round(p90),
        ess=round(ess, 1),
        uncertainty=round(uncertainty, 4),
        safe_cap=fq.conservative or 0,
        recovery_price=fq.recovery or 0,
        limits=(int(limits[0]), int(limits[1]) if limits[1] is not None else None) if limits else None,
    )

    return dict(
        tier=eff_tier,
        tier_name=rule.name,
        strategy_id=engine.strategy_id,
        ev_revealed=round(ev_rev),
        ev_unknown=round(ev_unk),
        ev_total=round(projected_center),
        p15=round(p15),
        box_std=round(box_std),
        known_pct=round(known_ratio * 100),
        unknown_cells=board["unknown_cells"],
        eff_unknown=round(eff_unk, 1),
        dark_components=dark_components,
        counts=dict(colored_counts),
        exact_count=exact_cnt,
        implicit_exact_count=implicit_exact_cnt,
        max_bid=max_bid,
        raw_cap=round(raw_cap),
        notes=notes,
        clue_impacts=clue_impacts,
        facts={k: sorted(v) if isinstance(v, set) else v for k, v in facts.items() if not k.endswith("_info")},
        eff_round=eff_round,
    )


def evaluate_exact_calc_offers(
    engine,
    state: dict,
    text_clues: Sequence[str],
    agent_mode: str,
    ev: dict,
    *,
    stage: str,
) -> List[dict]:
    """Run EXACT `calculator_model.offers_for` for `buy` (线索购买) or `clue_bid` (线索拍卖)."""
    board = state.get("board")
    if not board or not ev:
        return []
    eff_tier = ev.get("tier") or "mid"
    entry = 50000 if eff_tier == "mid" else 100000
    eff_round = int(ev.get("eff_round") or 1)
    role_name = AGENT_TO_CALC_ROLE.get(agent_mode, "")

    marks, stats, facts, rows, dark_tail, covered_count, dark_cells = _build_marks_and_stats(
        engine, state, text_clues or (), agent_mode, eff_round
    )
    est_low = state.get("est_low")
    est_high = state.get("est_high")
    reference = (int(est_low), int(est_high)) if (est_low and est_high and int(est_high) >= int(est_low) > 0) else None
    calc_state, _ = _build_reconciled_state(
        stats, marks, rows, reference, entry, dark_tail, eff_round, role_name,
        covered_count, dark_cells,
    )
    dc = ev.get("dark_components") or {}
    limits = dc.get("limits")
    if limits is not None:
        limits = (limits[0], limits[1])

    # Build exact offers list for offers_for
    raw_items = (state.get("clues") or []) if stage == "buy" else (state.get("clue_bids") or [])
    offers = []
    for i, c in enumerate(raw_items):
        txt = c.get("text") or ""
        cid = match_clue_cid(txt)
        if stage == "buy":
            cost = c.get("price")
            obtained = bool(c.get("bought") or c.get("purchased"))
            who = 1 if obtained else 0
            locked = False
        else:
            cost = c.get("next_bid") or c.get("cur_bid") or 0
            obtained = False
            who = 1 if c.get("is_leading") else 0
            locked = not bool(c.get("btn_enabled", True))
        offers.append({
            "slot": i + 1,
            "id": cid,
            "cost": cost,
            "obtained": obtained,
            "won": False,
            "locked": locked,
            "who": who,
            "_raw_text": txt,
            "_cur_bid": c.get("cur_bid", 0),
            "_next_bid": c.get("next_bid") or 0,
            "_btn_ok": bool(c.get("btn_enabled", True)),
        })

    # Category coverage from known clues & agent skills
    cat_cov: Dict[str, set] = defaultdict(set)
    for cat in facts.get("full_cats") or ():
        cat_cov[cat].update(("品质", "品类", "轮廓", "完整信息"))
    for cat in facts.get("known_rc_cats") or ():
        cat_cov[cat].update(("品质", "品类"))
    for cat in facts.get("known_ro_cats") or ():
        cat_cov[cat].update(("品质", "轮廓"))
    for cat in facts.get("cat_outline_cats") or ():
        cat_cov[cat].add("轮廓")

    purchase_history = tuple(
        cid for t in (text_clues or ()) if (cid := match_clue_cid(t)) is not None
    )
    frame = {
        "stage": "线索购买" if stage == "buy" else "线索拍卖",
        "offers": offers,
        "public_used": False,
        "category_coverage": {k: sorted(v) for k, v in cat_cov.items()},
        "purchase_history": purchase_history,
    }
    session = SimpleNamespace(
        turn=eff_round,
        roles=(role_name,),
        messages=[(0, "1P", str(t)) for t in (text_clues or ())],
        marks=marks,
    )
    quoted = cm.offers_for(frame, session, calc_state, limits, marks=marks)
    by_slot = {o["slot"]: o for o in offers}
    for row in quoted:
        orig = by_slot.get(row["slot"]) or {}
        row["text"] = orig.get("_raw_text", "")
        row["cur_bid"] = orig.get("_cur_bid", 0)
        row["next_bid"] = orig.get("_next_bid", 0)
        row["btn_ok"] = orig.get("_btn_ok", True)
    return quoted


def role_clue_score_adjust(
    text: str,
    base_score: float,
    why: str,
    agent_mode: str,
    ev: Optional[dict],
) -> Tuple[float, str]:
    """Role-aware clue filter matching clue_context.role_covers & role_strategy.py."""
    if not text or not ev:
        return base_score, why
    facts = ev.get("facts") or {}
    eff_round = int(ev.get("eff_round") or 1)
    rar_counts = facts.get("rarity_count") or {}
    cat_counts = facts.get("cat_count") or {}
    skill_id = AGENT_SKILL_IDS.get(agent_mode, 0)

    cid = match_clue_cid(text)
    if cid is not None and cid in cm.TEXT:
        eff = parse_clue_rule(cm.TEXT[cid])
        if cm.role_covers(skill_id, eff_round, eff):
            return 0.0, "技能已覆盖"
        if skill_id == 2:
            rt = cm.miyabi_reveal_turn(eff)
            if rt is not None and rt > eff_round:
                return 0.0, f"第{rt}回合技能可得"

    scope = None
    for r in ("Z", "S", "A", "B", "C"):
        if f"{r}级" in text or f"品质为{r}" in text:
            scope = r
            break
    if scope is None:
        for cat in CATEGORIES:
            if cat in text:
                scope = cat
                break
    known_cnt = rar_counts.get(scope) if scope in ("Z", "S", "A", "B", "C") else cat_counts.get(scope)
    if known_cnt == 0:
        return 0.0, f"{scope}已知0件，跳过"
    if known_cnt is not None and known_cnt > 0 and ("总价值" in text or "平均单件" in text) and base_score > 0:
        return min(100.0, base_score + 23.0), f"{why}+件数已知核小计"
    if skill_id == 12 and scope in NANGONG_PRECIOUS_CATS and "轮廓" in text and "价值" not in text and "品质" not in text:
        return 0.0, "南宫羽已显该品类轮廓"
    if skill_id == 3 and scope == ELLEN_COLLECTION_CAT and eff_round >= 2 and "轮廓" in text and "价值" not in text and "品质" not in text:
        return 0.0, "艾莲R2+已显收藏轮廓"
    if skill_id == 8 and eff_round >= 4 and "品质" in text and "价值" not in text and "品类" not in text and "轮廓" not in text and "完整信息" not in text:
        return 0.0, "蕾米埃尔R4已显全场品质"
    return base_score, why


def exact_calc_clue_max_bid(
    *,
    text: str,
    base_score: float,
    ev_total: float,
    uncertainty: float,
    spent: float,
    tier: str,
    agent_mode: str = "general",
    is_clue_bid: bool = False,
    info_coeff: float = 0.075,
    hard_cap: int = 80000,
) -> int:
    """Fallback single-clue bid estimator when full offers_for context is not supplied."""
    from .calc_exact.auction_policy import reveal_fraction

    if base_score <= 0 or ev_total <= 0:
        return 0
    rev = reveal_fraction(text)
    if is_clue_bid and agent_mode == "severian":
        rev = min(0.78, rev + 0.18)
    raw = info_coeff * float(ev_total) * max(0.04, min(1.0, float(uncertainty))) * rev
    raw *= max(0.0, min(1.35, float(base_score) / 65.0))
    return max(0, min(int(hard_cap), int(raw // 500) * 500))
