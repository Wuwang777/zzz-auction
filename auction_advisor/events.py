"""扫描线程与界面之间的不可变事件类型（中性模块，三层不依赖它）。"""

from __future__ import annotations

from dataclasses import dataclass

from .agents import DEFAULT_AGENT
from .settings import FINAL_BID_SNIPE_SECONDS


@dataclass(frozen=True)
class ScanSettings:
    ocr_device: str = "cpu"
    risk_mode: str = "conservative"
    tier: str = "mid"
    agent_mode: str = DEFAULT_AGENT
    paused: bool = False
    keep_z: bool = False
    keep_s: bool = False
    final_bid_seconds: int = FINAL_BID_SNIPE_SECONDS


@dataclass(frozen=True)
class ScanUpdate:
    head: str
    detail: str
    color: str
    ev_data: dict | None = None
    game_rect: dict | None = None
    action_hints: tuple = ()
    stage: str = "idle"
    round_num: int = 0
    timer: int | None = None
    board: dict | None = None
    text_clues: tuple = ()
    clues_seen: tuple = ()
    clue_bids_seen: tuple = ()
    spent: int = 0
    max_bid_seen: int = 0
    match_id: str | None = None
    active: bool = False
    settle_saved: bool = False
    frame_ms: int = 0
    backend: str = ""
    logged: str = "待机"
    tier_name: str = ""
    cell_ev: int = 0
    captured_at: float = 0.0
    captured_in_foreground: bool = False
    action_bid: int = 0
    action_patches: tuple[bytes, ...] = ()
    retention: tuple[bool, bool] | None = None
    agent_mode: str | None = None
    age_ms: int = 0
    perf: dict | None = None
    settle_can_continue: bool = False
    final_bid_seconds: int | None = None
    buy_continue_reason: str | None = None
    lobby_match_visible: bool = False


@dataclass(frozen=True)
class OcrStatus:
    backend: str


@dataclass(frozen=True)
class MatchSaved:
    record: dict
