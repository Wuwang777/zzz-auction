"""Match lifecycle, observed clues and settlement decisions."""

import logging
import re
import time
from copy import deepcopy
from datetime import datetime

from .. import settings as build_config, tier_rules
from ..agents import AGENT_NAMES, DEFAULT_AGENT, read_skill_evidence
from ..clues import normalize_clue_text
from ..settlement_board import unavailable_board
from ..settings import FINAL_BID_SNIPE_SECONDS


logger = logging.getLogger(__name__)


class MatchSession:
    """自动追踪单局状态、公共线索同步进度与匹配流转上下文"""

    def __init__(self, store, on_saved, read_settled_board):
        self.store = store
        self.on_saved = on_saved
        self.read_settled_board = read_settled_board
        self.tier = "mid"
        self.vip_latched = False
        self.unsupported_agent_latched = False
        self.lobby_agent = None
        self.agent_fallback = DEFAULT_AGENT
        self.previous_stage = None
        self.saw_match_found = False
        self.saw_explicit_decline = False
        self.saw_all_ready = False
        self.saw_timeout_bar = False
        self.lobby_return_ts = None
        self.was_declined = False
        self.decline_reason = ""
        self.entering_room = False
        self.reset()

    def reset(self):
        self.active = False
        self.match_id = None
        self.agent_mode = None
        self.last_board_state = None
        self.last_board_has_timer = False
        self.last_ev = None
        self.valuation_trace = []
        self.last_board_img = None
        self.max_bid_seen = 0
        self.clues_seen = []
        self.clue_bids_seen = []
        self.text_clues = []
        self._norm_clues = set()
        self.max_round_seen = 0
        self.in_public_round = 0
        self.public_synced_rounds = set()
        self.in_clue_bid = False
        self.pre_bid_spent = None
        self.unsynced_bid_clue = False
        self.saw_final_bid = False
        self.max_spent_seen = 0
        self.settle_val = None
        self.settle_stable = 0
        self.settle_saved = False
        self.last_settle_img = None
        self.last_settle_info = None
        self.settled_board = None
        self.settle_board_attempts = 0
        self.last_flushed_pnl = None
        self.last_flushed_ev = None
        self.last_timer_stage = None
        self.last_timer_val = None
        self.last_timer_ts = 0.0

    def estimate_timer(self, state, now_ts=None):
        """追踪同阶段倒计时，防止单帧漏读导致错过 ≤5s 出价窗口。"""
        now_ts = time.monotonic() if now_ts is None else now_ts
        stage = state.get("stage")
        timer = state.get("timer")
        if timer is not None:
            self.last_timer_stage = stage
            self.last_timer_val = int(timer)
            self.last_timer_ts = now_ts
            return int(timer)
        if (
            self.last_timer_stage == stage
            and self.last_timer_val is not None
            and 0.0 <= now_ts - self.last_timer_ts <= 8.0
        ):
            return max(0, int(round(self.last_timer_val - (now_ts - self.last_timer_ts))))
        return None

    def _start_new_match(self):
        if self.active and not self.settle_saved and self.last_settle_info is not None:
            self._flush(self.last_settle_img, self.last_settle_info)
        self.reset()
        self.active = True
        self.match_id = datetime.now().strftime("match_%Y%m%d_%H%M%S")
        self.agent_mode = self.lobby_agent or self.agent_fallback
        logger.info("新对局开始 | match_id=%s tier=%s agent=%s", self.match_id, self.tier, self.agent_mode)

    def update_flow_flags(self, state, now_ts=None):
        """精确区分「全员准备后进房间的1~2秒加载延迟」与「明显红叉拒接 / 倒计时耗尽未点接受」"""

        now_ts = time.time() if now_ts is None else now_ts
        st = state["stage"]
        inf_t = tier_rules.infer_tier_from_state(state)
        if inf_t == "vip":
            self.vip_latched = True
        elif inf_t == "mid":
            self.vip_latched = False
        if st == "lobby" and self.previous_stage not in ("lobby", "matching", "match_found", "other"):
            self.lobby_agent = None
            self.unsupported_agent_latched = False
        if state.get("lobby_agent"):
            self.lobby_agent = state["lobby_agent"]
            self.unsupported_agent_latched = bool(
                build_config.MID_ONLY and self.lobby_agent not in AGENT_NAMES
            )
        self.previous_stage = st
        if st == "match_found":
            self.saw_match_found = True
            self.lobby_return_ts = None
            self.was_declined = False
            self.entering_room = False
            if state.get("any_declined"):
                self.saw_explicit_decline = True
            if state.get("all_ready"):
                self.saw_all_ready = True
            if state.get("bar_almost_out"):
                self.saw_timeout_bar = True
                return
            return
        if st == "matching":
            if (
                self.active
                and not self.settle_saved
                and self.last_settle_info is not None
            ):
                self._flush(self.last_settle_img, self.last_settle_info)
            self.saw_match_found = False
            self.saw_explicit_decline = False
            self.saw_all_ready = False
            self.saw_timeout_bar = False
            self.lobby_return_ts = None
            self.was_declined = False
            self.entering_room = False
            return
        if st == "lobby":
            if (
                self.active
                and not self.settle_saved
                and self.last_settle_info is not None
            ):
                self._flush(self.last_settle_img, self.last_settle_info)
            if self.settle_saved:
                self.reset()
            if self.saw_match_found:
                if self.saw_explicit_decline:
                    self.was_declined = True
                    self.decline_reason = "有玩家点击了拒绝"
                    self.entering_room = False
                    self.saw_match_found = False
                    return
                if self.lobby_return_ts is None:
                    self.lobby_return_ts = now_ts
                elapsed = now_ts - self.lobby_return_ts
                wait_limit = (
                    4.5 if self.saw_all_ready else 1.8 if self.saw_timeout_bar else 3.0
                )
                if elapsed < wait_limit:
                    self.entering_room = True
                    self.was_declined = False
                    return
                self.entering_room = False
                self.was_declined = True
                self.decline_reason = "有人超时未点接受"
                self.saw_match_found = False
                return
            return
        if st in (
            "stage_popup",
            "buy",
            "public",
            "clue_bid",
            "clue_log",
            "rush",
            "final_bid",
        ):
            self.saw_match_found = False
            self.saw_explicit_decline = False
            self.saw_all_ready = False
            self.saw_timeout_bar = False
            self.lobby_return_ts = None
            self.was_declined = False
            self.entering_room = False

    def _check_new_match_boundary(self, state):
        stage = state["stage"]
        if stage == "stage_popup" and state.get("round_num") == 1:
            if not self.active or self.settle_saved:
                self._start_new_match()
            return
        if stage not in ("buy", "public", "clue_bid", "clue_log", "rush", "final_bid"):
            return
        rn = state.get("round_num", 0)
        if self.settle_saved:
            if stage == "final_bid" or rn == 5:
                return
            self._start_new_match()
            return
        if not self.active:
            self._start_new_match()
            return
        spent = state.get("spent") or 0
        if rn == 1:
            if self.max_round_seen >= 2 or self.saw_final_bid:
                self._start_new_match()
                return
        if rn == 1:
            if stage == "buy":
                if spent == 0:
                    if self.max_spent_seen >= 2000:
                        self._start_new_match()

    def collect_text_clues(self, state):
        """累积本局去重文字线索，并更新当前回合「公共线索 -> 已有线索记录」同步完成标记"""

        stage = state["stage"]
        self.update_flow_flags(state)
        if build_config.MID_ONLY:
            if self.vip_latched or self.unsupported_agent_latched:
                return []
        self._check_new_match_boundary(state)
        if stage in ("buy", "public", "clue_bid", "clue_log", "rush", "final_bid"):
            rn = state.get("round_num", 0)
            if 1 <= rn <= 4:
                self.max_round_seen = max(self.max_round_seen, rn)
            if stage == "public":
                self.in_public_round = rn or self.max_round_seen or 1
            if stage == "final_bid":
                self.saw_final_bid = True
            cur_sp = state.get("spent")
            if stage == "clue_bid":
                if not self.in_clue_bid:
                    self.in_clue_bid = True
                    self.pre_bid_spent = (
                        cur_sp if cur_sp is not None else self.max_spent_seen
                    )
                elif (
                    cur_sp is not None
                    and self.pre_bid_spent is not None
                    and cur_sp > self.pre_bid_spent
                ):
                    self.unsynced_bid_clue = True
            elif stage in ("rush", "buy", "public", "final_bid") and self.in_clue_bid:
                if (
                    cur_sp is not None
                    and self.pre_bid_spent is not None
                    and cur_sp > self.pre_bid_spent
                ):
                    self.unsynced_bid_clue = True
                self.in_clue_bid = False
            self.max_spent_seen = max(self.max_spent_seen, cur_sp or 0)
        cand = []
        if stage == "clue_log" and not state.get("log_on_table_tab"):
            cand.extend(state.get("clue_log") or [])
            sync_r = (
                state.get("round_num")
                or self.in_public_round
                or self.max_round_seen
                or 1
            )
            self.public_synced_rounds.add(sync_r)
            self.unsynced_bid_clue = False
        elif stage == "public":
            pcs = state.get("public_clues") or (
                [state["public_clue"]] if state.get("public_clue") else []
            )
            if pcs:
                for pc in pcs:
                    cand.append(pc if "线" in pc else "公共线索：" + pc)
                sync_r = (
                    state.get("round_num")
                    or self.in_public_round
                    or self.max_round_seen
                    or 1
                )
                self.public_synced_rounds.add(sync_r)
        elif stage == "buy":
            for c in state.get("clues") or []:
                t = c.get("text", "")
                if not t or "?" in t or "？" in t:
                    continue
                if "已揭示" in t or re.search(r"(?:为|[:：])\s*[\d,ZSABC乙]", t):
                    cand.append(t)
                elif c.get("purchased"):
                    cand.append("个人线索：" + t)
        for t in cand:
            if len(t) < 6 or not any("一" <= ch <= "鿿" for ch in t):
                continue
            if "总件数" in t and "平均单价" in t:
                continue
            norm = normalize_clue_text(t)
            if re.search("\\d,\\d{1,2}(?!\\d)", norm):
                continue
            if not norm:
                continue
            if norm not in self._norm_clues:
                self._norm_clues.add(norm)
                self.text_clues.append(t)
        return self.text_clues

    def agent_skill(self, state, agent):
        lines = (
            state.get("skill_lines")
            or state.get("clue_log")
            or state.get("public_clues")
            or []
        )
        ev = read_skill_evidence(agent, lines)
        for syn in ev.get("synthetic_clues") or []:
            norm = normalize_clue_text(syn)
            if norm and norm not in self._norm_clues:
                self._norm_clues.add(norm)
                self.text_clues.append(syn)
        return ev

    def is_public_synced(self, state):
        cur_r = (
            state.get("round_num") or self.in_public_round or self.max_round_seen or 1
        )
        return cur_r in self.public_synced_rounds

    def update(self, img, state, adv):
        if build_config.MID_ONLY:
            if self.vip_latched or self.unsupported_agent_latched:
                return
        stage = state["stage"]
        if stage in ("buy", "public", "clue_bid", "clue_log", "rush", "final_bid"):
            self._check_new_match_boundary(state)
            ev = adv.get("ev")
            if ev and ev.get("tier"):
                self.tier = ev["tier"]
            tmr = state.get("timer")
            allow_board = (
                state.get("board") is not None
                and not state.get("board_occluded")
                and stage != "clue_log"
                and tmr != 0
                and not (
                    stage == "final_bid" and tmr is None and self.last_board_has_timer
                )
            )
            if allow_board:
                has_stk = bool((state.get("board") or {}).get("has_chat_sticker"))
                prev_clean_same_stage = (
                    self.last_board_state is not None
                    and self.last_board_state.get("stage") == stage
                    and not (self.last_board_state.get("board") or {}).get(
                        "has_chat_sticker"
                    )
                    and len((state["board"] or {}).get("items") or [])
                    <= len(
                        (self.last_board_state.get("board") or {}).get("items") or []
                    )
                )
                if not has_stk or not prev_clean_same_stage:
                    self.last_board_state = {
                        "round": state["round_num"],
                        "stage": stage,
                        "est_low": state["est_low"],
                        "est_high": state["est_high"],
                        "spent": state["spent"],
                        "board": state["board"],
                        "agent_skill": deepcopy(state.get("agent_skill") or {}),
                    }
                    if stage == "final_bid" and tmr is not None and tmr >= 1:
                        self.last_board_has_timer = True
                    self.last_ev = ev
                    self.last_board_img = img.copy()
            if stage == "buy" and state.get("clues"):
                texts = [c["text"] for c in state["clues"] if c["text"]]
                if texts and (
                    not self.clues_seen
                    or self.clues_seen[-1]["round"] != state["round_num"]
                ):
                    self.clues_seen.append(
                        {"round": state["round_num"], "clues": texts}
                    )
            if stage == "clue_bid" and state.get("clue_bids"):
                btexts = [c["text"] for c in state["clue_bids"] if c.get("text")]
                if btexts and (
                    not self.clue_bids_seen
                    or self.clue_bids_seen[-1]["round"] != state["round_num"]
                ):
                    self.clue_bids_seen.append(
                        {"round": state["round_num"], "clues": btexts}
                    )
            if stage == "final_bid":
                if state.get("bids"):
                    self.max_bid_seen = max(self.max_bid_seen, max(state["bids"]))
                    return
                return
            return
        if stage == "settle":
            if self.active:
                if not self.settle_saved:
                    s = state.get("settle") or {}
                    bv = s.get("box_value")
                    min_valid_bv = 1500000 if self.tier == "vip" else 500000
                    if bv is not None:
                        if bv >= min_valid_bv:
                            self.last_settle_info = s
                            if bv == self.settle_val:
                                self.settle_stable += 1
                            else:
                                self.settle_val = bv
                                self.settle_stable = 1
                                self.settled_board = None
                                self.settle_board_attempts = 0
                            if self.settled_board is None:
                                self.last_settle_img = img.copy()
                            if self.settle_stable >= 2:
                                self._capture_settled_board(img, bv)
                                if self.settled_board["status"] == "complete" or self.settle_board_attempts >= 3:
                                    self._flush(self.last_settle_img, s)

    def _capture_settled_board(self, image, box_value):
        try:
            candidate = self.read_settled_board(image, box_value)
        except (OSError, ValueError):
            logger.exception("无法解析结算棋盘 | match_id=%s", self.match_id)
            candidate = unavailable_board(box_value)
        self.settle_board_attempts += 1
        current = self.settled_board
        if current is None or self._settled_board_quality(candidate) > self._settled_board_quality(current):
            self.settled_board = candidate
            self.last_settle_img = image.copy()

    @staticmethod
    def _settled_board_quality(board):
        return (
            board["status"] == "complete", board["matched_cells"], board["occupied_cells"],
            -abs(board["value_difference"] or 0),
        )

    def record_valuation(self, state, advice, hints, risk_mode, timer):
        stage = state["stage"]
        if (
            not self.active
            or self.settle_saved
            or (build_config.MID_ONLY and (self.vip_latched or self.unsupported_agent_latched))
            or stage not in ("buy", "public", "clue_bid", "clue_log", "rush", "final_bid")
        ):
            return
        snapshot = {
            "stage": stage, "round_num": state.get("round_num") or 0,
            "max_round_seen": self.max_round_seen, "board": state.get("board"),
            "board_occluded": bool(state.get("board_occluded")),
            "est_low": state.get("est_low"), "est_high": state.get("est_high"),
            "spent": state.get("spent"), "clues": state.get("clues") or [],
            "clue_bids": state.get("clue_bids") or [], "bids": state.get("bids") or [],
            "my_bid": state.get("my_bid"), "bid_step": state.get("bid_step"),
            "is_leading": state.get("is_leading"), "final_can_raise": state.get("final_can_raise"),
            "text_clues": list(self.text_clues), "risk_mode": risk_mode,
            "agent_mode": self.agent_mode, "agent_skill": state.get("agent_skill"),
            "hint_keys": [hint.key for hint in hints if not hint.secondary],
            "final_bid_window": stage == "final_bid" and timer is not None and 0 < timer <= FINAL_BID_SNIPE_SECONDS,
        }
        if stage == "final_bid":
            current_bid = max(snapshot["bids"], default=0)
            snapshot["next_bid"] = tier_rules.get_tier_rule(self.tier).next_valid_bid(
                current_bid, detected_step=state.get("bid_step") or 0
            )
        if self.valuation_trace and self.valuation_trace[-1]["state"] == snapshot:
            return
        ev = advice.get("ev") or {}
        self.valuation_trace.append({
            "observed_at": datetime.now().isoformat(timespec="milliseconds"),
            "timer": timer, "state": deepcopy(snapshot), "recommendation": advice["headline"],
            "prediction": {key: ev[key] for key in (
                "ev_total", "ev_revealed", "ev_unknown", "p15", "max_bid", "dark_components",
            ) if key in ev},
        })

    def _flush(self, settle_img, settle_info):
        tv = settle_info.get("box_value")
        if self.settled_board is None:
            self._capture_settled_board(settle_img, tv)
        wc = settle_info.get("winner_cost")
        won = bool(settle_info.get("won"))
        fee = 100000 if self.tier == "vip" else 50000
        spent_f = int(
            (self.last_board_state or {}).get("spent") or self.max_spent_seen or 0
        )
        rebate_f = (
            0
            if won
            else int(0.25 * max(0, int(wc) - int(tv)))
            if tv is not None and wc is not None
            else 0
        )
        if won and settle_info.get("winner_pnl") is not None:
            my_pnl_f = int(settle_info["winner_pnl"])
        elif tv is not None and wc is not None:
            my_pnl_f = int(tv) - int(wc) if won else -fee - spent_f + rebate_f
        else:
            my_pnl_f = None
        settle_enriched = dict(settle_info, my_pnl=my_pnl_f, rebate=rebate_f)
        rec = {
            "match_id": self.match_id,
            "tier": self.tier,
            "agent_mode": self.agent_mode or self.agent_fallback,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "pre_auction": self.last_board_state,
            "settled_board": self.settled_board,
            "prediction": self.last_ev,
            "valuation_trace": self.valuation_trace,
            "max_bid_seen": self.max_bid_seen,
            "clues_seen": self.clues_seen,
            "clue_bids_seen": self.clue_bids_seen,
            "text_clues": self.text_clues,
            "settle": settle_enriched,
        }
        summary = {
            "match_id": self.match_id,
            "tier": self.tier,
            "agent_mode": self.agent_mode or self.agent_fallback,
            "box_value": settle_info.get("box_value"),
            "winner_cost": settle_info.get("winner_cost"),
            "winner_pnl": settle_info.get("winner_pnl"),
            "my_pnl": my_pnl_f,
            "pred_ev": (self.last_ev or {}).get("ev_total"),
            "pred_cap": (self.last_ev or {}).get("max_bid"),
            "known_pct": (self.last_ev or {}).get("known_pct"),
        }
        try:
            self.store.save_match(rec, self.last_board_img, settle_img, summary)
        except (OSError, TypeError, ValueError):
            logger.exception("Could not save match %s", self.match_id)
            return
        self.last_flushed_pnl = my_pnl_f
        self.last_flushed_ev = summary["pred_ev"]
        self.settle_saved = True
        logger.info(
            "对局结算已保存 | match_id=%s tier=%s box=%s cost=%s my_pnl=%s pred_ev=%s",
            self.match_id,
            self.tier,
            summary["box_value"],
            summary["winner_cost"],
            my_pnl_f,
            summary["pred_ev"],
        )
        self.on_saved(rec)
