"""Shape match records and scan updates for the desktop interface."""

import re

from .settings import APP_VERSION, RISK_PRESETS, RULE_UPDATE_NOTE
from .tier_rules import get_tier_rule


# 界面用的紧凑描述（完整文案在 menu 字段里，供悬停提示）
RISK_SHORT = {
    "conservative": "防亏优先 · 稳健停手",
    "neutral": "预估仓位 - 已投资",
    "aggressive": "高弹性 · 冲刺抢包",
}


def _slim_board(board):
    if not board:
        return None
    keep = (
        "r",
        "c",
        "w",
        "h",
        "cells",
        "rarity",
        "dashed",
        "category",
        "exact_value",
        "full_info",
        "feasible_shapes",
    )
    items = [{k: it[k] for k in keep if k in it} for it in board.get("items") or []]
    return {
        "items": items,
        "unknown_cells": board.get("unknown_cells"),
        "revealed_cells": board.get("revealed_cells"),
        "has_chat_sticker": board.get("has_chat_sticker"),
    }


def _match_start(match_id):
    m = re.match(r"match_(\d{8})_(\d{6})", match_id or "")
    if not m:
        return None
    d, t = m.group(1), m.group(2)
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}"


def history_row(match_id, rec):
    """把一条 match.json 记录压成列表行。"""
    pred = rec.get("prediction") or {}
    st = rec.get("settle") or {}
    pre = rec.get("pre_auction") or {}
    if st.get("box_value") is None or st.get("winner_cost") is None:
        return None
    won = bool(st.get("won"))
    box = int(st["box_value"])
    wcost = int(st["winner_cost"])
    spent = int(pre.get("spent") or 0)
    rebate = st.get("rebate")
    if rebate is None:
        rebate = 0 if won else int(0.25 * max(0, wcost - box))
    my_pnl = st.get("my_pnl")
    if my_pnl is None:
        if won:
            my_pnl = int(st["winner_pnl"]) if st.get("winner_pnl") is not None else box - wcost
        else:
            my_pnl = -50000 - spent + int(rebate)
    return {
        "id": match_id,
        "ts": rec.get("timestamp"),
        "start": _match_start(match_id),
        "tier": rec.get("tier"),
        "ev": pred.get("ev_total"),
        "cap": pred.get("max_bid"),
        "p15": pred.get("p15"),
        "known": pred.get("known_pct"),
        "eff_round": pred.get("eff_round") or 0,
        "spent": spent,
        "won": won,
        "box": box,
        "wcost": wcost,
        "rebate": int(rebate),
        "my_pnl": int(my_pnl),
    }


def detail_payload(rec):
    """单局详情：最终棋盘布局 + 当局全部线索 + 估值与结算。"""
    pred = rec.get("prediction") or {}
    pre = rec.get("pre_auction") or {}
    return {
        "round": pre.get("round"),
        "agent_mode": rec.get("agent_mode") or "miyabi",
        "stage": pre.get("stage"),
        "spent": pre.get("spent"),
        "est_low": pre.get("est_low"),
        "est_high": pre.get("est_high"),
        "board": _slim_board(pre.get("board")),
        "settled_board": rec.get("settled_board"),
        "text_clues": rec.get("text_clues") or [],
        "clues_seen": rec.get("clues_seen") or [],
        "clue_bids_seen": rec.get("clue_bids_seen") or [],
        "max_bid_seen": rec.get("max_bid_seen"),
        "clue_impacts": pred.get("clue_impacts") or [],
        "notes": pred.get("notes") or [],
        "counts": pred.get("counts") or {},
        "exact_count": pred.get("exact_count"),
        "box_std": pred.get("box_std"),
        "raw_cap": pred.get("raw_cap"),
        "eff_unknown": pred.get("eff_unknown"),
        "unknown_cells": pred.get("unknown_cells"),
        "settle": rec.get("settle") or {},
    }


def load_history(store):
    rows = []
    for match_id, rec in store.iter_matches():
        row = history_row(match_id, rec)
        if row:
            rows.append(row)
    return rows


def load_detail(store, match_id):
    for mid, rec in store.iter_matches():
        if mid == match_id:
            return detail_payload(rec)
    return None


# ---------------------------------------------------------------- 事件转换


def update_payload(upd):
    return {
        "type": "update",
        "head": upd.head,
        "detail": upd.detail,
        "color": upd.color,
        "ev": upd.ev_data,
        "stage": upd.stage,
        "round": upd.round_num,
        "timer": upd.timer,
        "board": _slim_board(upd.board),
        "text_clues": list(upd.text_clues),
        "clues_seen": list(upd.clues_seen),
        "clue_bids_seen": list(upd.clue_bids_seen),
        "spent": upd.spent,
        "max_bid_seen": upd.max_bid_seen,
        "match_id": upd.match_id,
        "active": upd.active,
        "settle_saved": upd.settle_saved,
        "frame_ms": upd.frame_ms,
        "backend": upd.backend,
        "logged": upd.logged,
        "tier_name": upd.tier_name,
        "agent_mode": upd.agent_mode,
        "cell_ev": upd.cell_ev,
    }


def ready_payload(adapters, store, engine):
    tier_key = "mid"
    tier = engine.get_tier_rule(tier_key)
    devices = [{"spec": "cpu", "name": "CPU 模式", "desc": "ONNX Runtime 多线程", "tag": "Compatible", "ready": True}]
    for g in adapters or []:
        backend = g.get("backend")
        prefix = "DML" if backend == "dml" else "TRT-RTX"
        tag = "All GPU" if backend == "dml" else "RTX Only"
        devices.append(
            {
                "spec": g.get("spec"),
                "name": f"{prefix} {g.get('id')} · {g.get('short_name')}",
                "desc": f"{g.get('full_name')}",
                "tag": tag,
                "ready": bool(g.get("ep_ready")),
            }
        )
    return {
        "type": "ready",
        "version": APP_VERSION,
        "rule_updated": RULE_UPDATE_NOTE,
        "tier": {
            "name": tier.name,
            "entry_fee": tier.entry_fee,
            "start_bid": tier.start_bid,
            "bid_step": tier.bid_step,
            "cell_ev": engine.get_cell_ev(tier_key),
        },
        "devices": devices,
        "risk": [
            {
                "k": k,
                "name": v["short"],
                "desc": RISK_SHORT.get(k, v["short"]),
                "menu": v["menu"],
            }
            for k, v in RISK_PRESETS.items()
        ],
        "strategies": [
            {
                "k": p.id,
                "name": p.name,
                "desc": p.desc,
                "target_tier": p.target_tier,
                "tag": f"{p.id}.json",
                "updated_at": p.updated_at,
            }
            for p in engine.list_strategies()
        ],
        "prefs": {**store.load_prefs(), "strategy_id": engine.strategy_id},
    }


# ---------------------------------------------------------------- 命令


def replay_update(rec):
    """把一条已保存记录还原成 update 事件，供桌面回放使用。"""
    pred = rec.get("prediction") or {}
    pre = rec.get("pre_auction") or {}
    st = rec.get("settle") or {}
    return {
        "type": "update",
        "head": "回放 · " + str(rec.get("match_id")),
        "detail": "调试回放模式，未抓屏",
        "color": "#66d9ef",
        "ev": pred or None,
        "stage": pre.get("stage") or "final_bid",
        "agent_mode": rec.get("agent_mode") or "miyabi",
        "round": pre.get("round") or 0,
        "timer": None,
        "board": _slim_board(pre.get("board")),
        "text_clues": rec.get("text_clues") or [],
        "clues_seen": rec.get("clues_seen") or [],
        "clue_bids_seen": rec.get("clue_bids_seen") or [],
        "spent": pre.get("spent") or 0,
        "max_bid_seen": rec.get("max_bid_seen") or 0,
        "match_id": rec.get("match_id"),
        "active": True,
        "settle_saved": bool(st),
        "frame_ms": 0,
        "backend": "replay",
        "logged": "已记录本局" if st else "记录中…",
        "tier_name": get_tier_rule(rec.get("tier") or "mid").name,
        "cell_ev": 0,
    }
