"""每帧的组装点：观测 → 求解 → 执行回执。

这是唯一同时认识三层的模块。扫描线程只负责采集和发事件，
识别、决策、动作三件事分别由 vision / solver / executor 完成。
"""

from __future__ import annotations

import time

from . import confirmation, conversion, settings, tier_rules
from .agents import AGENT_NAMES
from .contracts import Decision, Observation, SolveContext
from .events import ScanSettings, ScanUpdate
from .executor.click import capture_action_patches
from .executor.hints import hints_from_actions
from .solver import solver_for


class FramePipeline:
    def __init__(self, session, engine, solver=None):
        self.session = session
        self.engine = engine
        self.solver = solver or solver_for(engine)
        self._skip_key = None
        self._skip_since = 0.0

    def _check_buy(self, state, decision, hwnd, captured_at):
        """The header can appear before the three offers have finished animating."""
        cards = state.get("clues") or []
        bought = any(c.get("bought") or c.get("purchased") for c in cards)
        action = next((a.kind for a in decision.actions if not a.secondary), "")
        previous = self._skip_key
        self._skip_key = None

        def wait(detail):
            return Decision(headline="正在核对购买线索", detail=detail,
                            color="#ffd966", stage="buy", ev=decision.ev), None

        offers = tuple(((c.get("text") or "").strip(), c.get("price")) for c in cards)
        if not bought and (action.startswith("buy_slot_") or action == "continue_btn"):
            if len(offers) != 3 or any(not text or price is None for text, price in offers):
                return wait("等待三条线索和价格显示完整。")
        if action != "continue_btn":
            return decision, None
        if not state.get("can_continue") or not state.get("buy_continue_visible"):
            return wait("等待「继续」按钮。")
        if bought:
            return decision, "purchased"
        self._skip_key = (hwnd, self.session.match_id, state.get("round_num"), offers)
        if previous != self._skip_key:
            self._skip_since = captured_at
        if captured_at - self._skip_since < 0.8:
            return wait("正在复核三条线索，确认本轮是否跳过。")
        return decision, "skip"

    # ------------------------------------------------------------------
    def process(
        self, img, state, stage, rect, started, backend, options: ScanSettings,
        captured_at=0.0, captured_in_foreground=False,
    ) -> ScanUpdate:
        session = self.session
        engine = self.engine
        if stage != "buy":
            self._skip_key = None
        if stage in (conversion.STAGE, confirmation.STAGE):
            session.clear_settlement_observation()
            return self._process_dialog(
                img, state, stage, rect, started, backend, options,
                captured_at, captured_in_foreground,
            )

        auto_tier = state.get("lobby_tier") or tier_rules.infer_tier_from_state(state)
        if settings.MID_ONLY:
            tier = "mid"
        else:
            tier = auto_tier or options.tier

        session.tier = tier
        session.agent_fallback = options.agent_mode
        text_clues = session.collect_text_clues(state)
        agent = (
            session.lobby_agent if stage in ("lobby", "matching", "match_found")
            else session.agent_mode or session.lobby_agent
        ) or options.agent_mode
        if (
            stage not in ("lobby", "matching", "match_found")
            and not session.unsupported_agent_latched
            and agent in AGENT_NAMES
        ):
            state["agent_skill"] = session.agent_skill(state, agent)
        est_timer = session.estimate_timer(state, now_ts=captured_at or None)
        context = dict(
            was_declined=session.was_declined,
            decline_reason=session.decline_reason,
            entering_room=session.entering_room,
            public_synced=session.is_public_synced(state),
            unsynced_bid_clue=session.unsynced_bid_clue,
            settle_saved=session.settle_saved,
            vip_latched=session.vip_latched,
            unsupported_agent_latched=session.unsupported_agent_latched,
            est_timer=est_timer,
            final_bid_captured_at=captured_at,
            final_bid_seconds=options.final_bid_seconds,
        )
        if stage == "settle":
            session.update(img, state, {}, captured_at=captured_at or None)
            context.update(
                settle_saved=session.settle_saved,
                settle_reveal_stable=session.settle_reveal_stable,
                settle_can_continue=session.settle_can_continue,
                last_my_pnl=session.last_flushed_pnl,
                last_pred_ev=session.last_flushed_ev,
            )
        if (
            state.get("board_occluded")
            and session.last_board_state
            and session.last_board_state.get("board")
        ):
            state["board"] = session.last_board_state["board"]

        # ---- 求解（视觉已经把信息维护在这里，求解器只读不信） ----
        observation = Observation(
            state=state,
            captured_at=captured_at,
            region_version=getattr(session, "region_version", 0),
        )
        solve_ctx = SolveContext(
            catalog=getattr(engine, "items", None),
            tier=tier,
            tier_rule=tier_rules.get_tier_rule(tier),
            strategy=getattr(engine, "strategy", None),
            agent=agent,
            risk_mode=options.risk_mode,
            max_round=session.max_round_seen,
            ui_ctx=context,
            text_clues=tuple(text_clues or ()),
        )
        decision = self.solver.solve(observation, solve_ctx)
        buy_continue_reason = None
        if stage == "buy":
            decision, buy_continue_reason = self._check_buy(
                state, decision, rect.get("hwnd"), captured_at or started,
            )
        advice = decision.as_advice()

        if stage != "settle":
            session.update(img, state, advice)

        elapsed_ms = int((time.monotonic() - started) * 1000)
        logged = (
            "已记录本局"
            if session.settle_saved
            else "记录中…"
            if session.active
            else "待机"
        )
        tier_name = tier_rules.get_tier_rule(tier).name
        cost = engine.get_cell_ev(tier)
        valuation = decision.ev or None
        if (
            not valuation
            and session.active
            and session.last_board_state
            and stage not in ("lobby", "matching", "match_found", "settle")
        ):
            valuation = engine.evaluate_board(
                dict(session.last_board_state, agent_skill=state.get("agent_skill")),
                text_clues,
                agent_mode=agent,
                max_round=session.max_round_seen,
                tier=tier,
                risk_mode=options.risk_mode,
            )

        # ---- 执行（只认 Action，不解析文案） ----
        hints = hints_from_actions(decision.actions)
        session.record_valuation(
            state, advice, hints, options.risk_mode, est_timer,
            final_bid_seconds=options.final_bid_seconds,
        )
        primary_hint = next((hint for hint in hints if not hint.secondary), None)
        action_patches = (
            capture_action_patches(img, rect, primary_hint)
            if captured_in_foreground and primary_hint else ()
        )
        action_bid = 0
        if hints and stage == "final_bid":
            action_bid = max(state.get("bids") or [0])
        elif hints and stage == "clue_bid":
            slot = int(hints[0].key.rsplit("_", 1)[1]) - 1
            bids = state.get("clue_bids") or []
            if slot < len(bids):
                action_bid = bids[slot].get("cur_bid") or 0

        board_state = session.last_board_state or {}
        return ScanUpdate(
            head=advice["headline"],
            detail=advice["detail"],
            color=advice["color"],
            ev_data=valuation,
            game_rect=dict(rect),
            action_hints=hints,
            stage=stage,
            round_num=int(state.get("round_num") or session.max_round_seen or 0),
            timer=est_timer,
            board=board_state.get("board"),
            text_clues=tuple(text_clues or ()),
            clues_seen=tuple(session.clues_seen),
            clue_bids_seen=tuple(session.clue_bids_seen),
            spent=int(board_state.get("spent") or session.max_spent_seen or 0),
            max_bid_seen=int(session.max_bid_seen or 0),
            match_id=session.match_id,
            active=bool(session.active),
            settle_saved=bool(session.settle_saved),
            settle_can_continue=context.get("settle_can_continue", False),
            buy_continue_reason=buy_continue_reason,
            lobby_match_visible=state.get("lobby_match_visible", False),
            frame_ms=elapsed_ms,
            backend=backend,
            logged=logged,
            tier_name=tier_name,
            cell_ev=int(cost),
            captured_at=captured_at,
            captured_in_foreground=captured_in_foreground,
            action_bid=action_bid,
            action_patches=action_patches,
            agent_mode=agent,
            age_ms=int((time.monotonic() - captured_at) * 1000) if captured_at else 0,
            final_bid_seconds=options.final_bid_seconds if stage == "final_bid" else None,
        )

    # ------------------------------------------------------------------
    def _process_dialog(
        self, img, state, stage, rect, started, backend, options,
        captured_at, captured_in_foreground,
    ) -> ScanUpdate:
        session = self.session
        retention = None
        if stage == confirmation.STAGE:
            head, detail, color, hints = confirmation.advise(state["confirmation"])
            logged = "记录中…" if session.active else "待机"
        else:
            retention = (options.keep_z, options.keep_s)
            head, detail, color, hints = conversion.advise(state["conversion"], *retention)
            logged = "物品转换"
        patches = (
            capture_action_patches(img, rect, hints[0])
            if captured_in_foreground and hints else ()
        )
        return ScanUpdate(
            head, detail, color, stage=stage, game_rect=dict(rect), action_hints=hints,
            match_id=session.match_id, captured_at=captured_at,
            captured_in_foreground=captured_in_foreground, action_patches=patches,
            frame_ms=int((time.monotonic() - started) * 1000), backend=backend,
            logged="已记录本局" if session.settle_saved else logged,
            settle_saved=session.settle_saved, retention=retention,
        )
