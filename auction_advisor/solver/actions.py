"""把一次求解结果翻译成结构化动作。

这一层以前长在执行器里（`action_hints.py` 用正则从中文文案里抠 slot / 上限），
现在归属求解侧：文案和动作由同一处产出，执行器只负责把动作画到屏幕上。

正则仍然保留在这里 —— 它是历史包袱，不是设计目标；新增求解器可以直接给出
`Action`，走 `Decision(actions=...)`，不必再来这里解析文案。
"""

from __future__ import annotations

import re

from ..contracts import Action


def _action(kind: str, label: str, color: str = "#00FF9C", secondary: bool = False,
            slot: int | None = None, max_price: int | None = None) -> Action:
    return Action(kind=kind, label=label, color=color, secondary=secondary,
                  slot=slot, max_price=max_price)


def derive_actions(
    stage: str, state: dict, headline: str, ui_ctx: dict | None = None,
    *, final_bid_seconds_left: int | None = None,
) -> tuple[Action, ...]:
    """根据当前阶段与建议文案，产出应在画面上高亮的动作序列。"""
    ui_ctx = ui_ctx or {}
    headline = str(headline or "")
    if not headline:
        return ()

    if ("代理人未适配" in headline or "仅支持代理人" in headline) and stage == "lobby":
        return (_action("lobby_agent", "切换已支持代理人", "#FFB020"),)
    if "仅支持「新贵场」" in headline and stage == "lobby":
        return (_action("lobby_mid_tier", "切回新贵场", "#FF4D5A"),)

    if stage == "lobby":
        if "切换至「富豪场」" in headline or "切回富豪场" in headline:
            return (_action("lobby_vip_tier", "先切换富豪场", "#FFB020"),)
        if "切换至「新贵场」" in headline or "切回新贵场" in headline:
            return (_action("lobby_mid_tier", "先切换新贵场", "#FFB020"),)
        if state.get("lobby_tier") == "low":
            return (_action("lobby_mid_tier", "先切换新贵场", "#FFB020"),)
        if "匹配" in headline and not ui_ctx.get("entering_room"):
            return (_action("lobby_match", "点击匹配", "#00FF9C"),)
        return ()

    if stage == "match_found":
        if (
            not state.get("self_ready")
            and not state.get("any_declined")
            and "准备" in headline
        ):
            return (_action("match_ready", "点击准备", "#00FF9C"),)
        return ()

    if stage == "clue_log":
        if state.get("log_on_table_tab") or ("记录" in headline and "页签" in headline):
            return (_action("clue_log_record_tab", "切换记录页签", "#FFD040"),)
        if "返回" in headline or "✕" in headline:
            return (_action("clue_log_close", "关闭线索", "#00FF9C"),)
        return ()

    if stage == "buy":
        if "同步" in headline and "线索" in headline:
            return (_action("clues_with_continue", "点此同步线索", "#FFD040"),)
        m_buy = re.search(r"建议买第\s*([123])\s*条", headline)
        if m_buy:
            slot = int(m_buy.group(1))
            return (_action(f"buy_slot_{slot}", f"购买第 {slot} 条", "#00FF9C", slot=slot),)
        if (
            "继续" in headline
            and state.get("can_continue", True)
            and "等待" not in headline
        ):
            return (_action("continue_btn", "点击继续", "#00FF9C"),)
        return ()

    if stage == "clue_bid":
        m_bid = re.search(r"选\s*选项\s*([123])\s*->\s*上限\s*([\d,]+)", headline)
        if m_bid:
            slot_txt, cap = m_bid.group(1), m_bid.group(2)
            slot = int(slot_txt)
            return (
                _action(f"bid_slot_{slot_txt}", f"竞价 · 上限 {cap}", "#00FF9C",
                        slot=slot, max_price=int(cap.replace(",", ""))),
                _action(f"bid_price_{slot_txt}", "", "#FFD040", secondary=True, slot=slot),
            )
        return ()

    if stage == "public":
        if (
            "继续" in headline
            and state.get("can_continue", True)
            and "等待" not in headline
        ):
            return (_action("continue_btn", "点击继续", "#00FF9C"),)
        return ()

    if stage == "rush":
        if "线索" in headline and "同步" in headline:
            return (_action("clues_solo", "点此同步线索", "#FFD040"),)
        return ()

    if stage == "final_bid":
        if "暂不出价" in headline:
            return ()
        m_follow = re.search(r"可跟到\s*([^\s(（]+)", headline)
        if m_follow:
            target_txt = m_follow.group(1)
            warn = "早开盘" in headline
            color = "#FFD040" if warn else "#00FF9C"
            t_val = final_bid_seconds_left if final_bid_seconds_left is not None else state.get("timer")
            if t_val is None:
                t_val = ui_ctx.get("est_timer")
            prefix = f"最后{t_val}s " if t_val is not None else ""
            return (
                _action("final_min_bid", f"{prefix}最低出价 → {target_txt}", color),
            )
        return ()

    if stage == "settle":
        if ui_ctx.get("settle_can_continue"):
            return (_action("settle_next", "点击下一步", "#00FF9C"),)
        return ()

    return ()


def derive_actions_from_advice(
    stage: str, state: dict, advice: dict | None, ui_ctx: dict | None = None
) -> tuple[Action, ...]:
    """优先使用求解器已经给出的结构化动作，缺失时从文案推导。"""
    advice = advice or {}
    precomputed = advice.get("actions")
    if precomputed is not None:
        return tuple(precomputed)
    return derive_actions(
        stage, state, advice.get("headline") or "", ui_ctx,
        final_bid_seconds_left=advice.get("final_bid_seconds_left"),
    )
