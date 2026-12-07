"""Modular JSON strategy profiles for valuation, bidding, and per-agent specialization."""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import settings as build_config
from .tier_rules import MID_RULE, VIP_RULE, TierRule


logger = logging.getLogger(__name__)
DEFAULT_STRATEGY_ID = "1207"


@dataclass(frozen=True)
class MidRiskConfig:
    safety_boost: float = 0.0
    std_k: float = 0.0
    tol_lo: float = 250000.0
    tol_hi: float = 250000.0
    min_known_for_boost: float = 1.0
    min_round_for_boost: int = 1
    big_win_target: float = 1000000.0
    use_aggressive_branch: bool = False


@dataclass(frozen=True)
class AgentStrategyConfig:
    desc: str = ""
    safety_base: Optional[float] = None
    safety_slope: Optional[float] = None
    unk_std_factor: Optional[float] = None
    p15_z_score: Optional[float] = None
    rebate_opportunity_rate: Optional[float] = None
    min_round_for_boost: Optional[int] = None
    min_known_for_boost: Optional[float] = None
    occupied_cell_rate_scale: bool = False
    clue_bid_mult: float = 1.0
    clue_bid_high_score: float = 95.0
    nangong_exclude_dark_precious: bool = True
    nangong_dark_rate_floor: float = 0.50
    nangong_big_box_boost: float = 0.0
    wanzhou_lock_std_threshold: float = 380000.0
    wanzhou_lock_safety_boost: float = 0.0
    promote_multi_high_rar_outlines: bool = False


DEFAULT_AGENT_CONFIG = AgentStrategyConfig()


@dataclass(frozen=True)
class ValuationParams:
    account_miss_z_for_conservation: bool = False
    miyabi_r3_sz_saturation_cells: Optional[float] = None
    miyabi_r3_sz_saturation_slope: float = 0.0
    miyabi_r3_sz_saturation_floor: float = 1.0
    miyabi_r2_exp_occ_cap_mid: float = 106.0
    unk_std_factor: float = 0.36
    unk_std_factor_s_known: float = 0.22
    p15_z_score: float = 1.05
    rebate_opportunity_rate: float = 0.0
    rebate_opportunity_cap: float = 250000.0
    mid_risk_modes: Dict[str, MidRiskConfig] = None  # type: ignore[assignment]
    agent_profiles: Dict[str, AgentStrategyConfig] = None  # type: ignore[assignment]

    def get_mid_risk(self, risk_mode: str) -> MidRiskConfig:
        modes = self.mid_risk_modes or DEFAULT_MID_RISK_MODES
        return modes.get(risk_mode, modes["conservative"])

    def get_agent_config(self, agent_mode: str) -> AgentStrategyConfig:
        profiles = self.agent_profiles or {}
        return profiles.get(agent_mode, DEFAULT_AGENT_CONFIG)


DEFAULT_MID_RISK_MODES: Dict[str, MidRiskConfig] = {
    "conservative": MidRiskConfig(
        safety_boost=0.0,
        std_k=0.0,
        tol_lo=250000.0,
        tol_hi=250000.0,
        min_known_for_boost=1.0,
        min_round_for_boost=1,
        use_aggressive_branch=False,
    ),
    "aggressive": MidRiskConfig(
        safety_boost=0.08,
        std_k=0.14,
        tol_lo=600000.0,
        tol_hi=700000.0,
        min_known_for_boost=0.45,
        min_round_for_boost=1,
        use_aggressive_branch=True,
    ),
}


@dataclass(frozen=True)
class StrategyProfile:
    id: str
    name: str
    desc: str
    updated_at: str
    tiers: Dict[str, TierRule]
    valuation: ValuationParams
    engine: str = "legacy"
    target_tier: Optional[str] = None
    exact_calc: Optional[Dict[str, object]] = None
    source_path: Optional[Path] = None

    def get_tier_rule(self, tier: str) -> TierRule:
        if build_config.MID_ONLY:
            return self.tiers.get("mid", MID_RULE)
        return self.tiers.get(tier, self.tiers.get("mid", MID_RULE))


def default_strategy_profile() -> StrategyProfile:
    """Built-in fallback used only when no usable strategy JSON is found."""
    return StrategyProfile(
        id=DEFAULT_STRATEGY_ID,
        name="内置兜底策略",
        desc="策略文件缺失时按 2026-12-05 原版规则兜底",
        updated_at="2026-12-05",
        tiers={"mid": MID_RULE, "vip": VIP_RULE},
        valuation=ValuationParams(
            mid_risk_modes=dict(DEFAULT_MID_RISK_MODES),
            agent_profiles={},
        ),
        source_path=None,
    )


def _parse_tier_rule(key: str, raw: dict, fallback: TierRule) -> TierRule:
    def _pair(val, default):
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (float(val[0]), float(val[1]))
        return default

    def _quad(val, default):
        if isinstance(val, (list, tuple)) and len(val) == 4:
            return tuple(int(x) for x in val)
        return default

    def _float_map(val, default):
        if isinstance(val, dict):
            return {str(k): float(v) for k, v in val.items()}
        return dict(default)

    return TierRule(
        key=key,
        name=str(raw.get("name", fallback.name)),
        entry_fee=int(raw.get("entry_fee", fallback.entry_fee)),
        start_bid=int(raw.get("start_bid", fallback.start_bid)),
        bid_step=int(raw.get("bid_step", fallback.bid_step)),
        default_cell_ev=float(raw.get("default_cell_ev", fallback.default_cell_ev)),
        ref_box_ev=float(raw.get("ref_box_ev", fallback.ref_box_ev)),
        value_power=float(raw.get("value_power", fallback.value_power)),
        rarity_value_power=_float_map(
            raw.get("rarity_value_power"), fallback.rarity_value_power
        ),
        rarity_prior=_float_map(raw.get("rarity_prior"), fallback.rarity_prior),
        p_box_has_z=float(raw.get("p_box_has_z", fallback.p_box_has_z)),
        miyabi_r3_sz_cell_ev=float(
            raw.get("miyabi_r3_sz_cell_ev", fallback.miyabi_r3_sz_cell_ev)
        ),
        miyabi_r2_asz_cell_ev=float(
            raw.get("miyabi_r2_asz_cell_ev", fallback.miyabi_r2_asz_cell_ev)
        ),
        z_cell_ev=float(raw.get("z_cell_ev", fallback.z_cell_ev)),
        s_cell_ev=float(raw.get("s_cell_ev", fallback.s_cell_ev)),
        a_cell_ev=float(raw.get("a_cell_ev", fallback.a_cell_ev)),
        safety_miyabi_r3=_pair(raw.get("safety_miyabi_r3"), fallback.safety_miyabi_r3),
        safety_general=_pair(raw.get("safety_general"), fallback.safety_general),
        clue_caps=_quad(raw.get("clue_caps"), fallback.clue_caps),
        clue_hard_max=int(raw.get("clue_hard_max", fallback.clue_hard_max)),
    )


def _opt_float(val):
    return float(val) if val is not None else None


def _opt_int(val):
    return int(val) if val is not None else None


def _parse_agent_profiles(raw: dict) -> Dict[str, AgentStrategyConfig]:
    out: Dict[str, AgentStrategyConfig] = {}
    if not isinstance(raw, dict):
        return out
    for agent_key, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue
        out[str(agent_key)] = AgentStrategyConfig(
            desc=str(cfg.get("desc", "")),
            safety_base=_opt_float(cfg.get("safety_base")),
            safety_slope=_opt_float(cfg.get("safety_slope")),
            unk_std_factor=_opt_float(cfg.get("unk_std_factor")),
            p15_z_score=_opt_float(cfg.get("p15_z_score")),
            rebate_opportunity_rate=_opt_float(cfg.get("rebate_opportunity_rate")),
            min_round_for_boost=_opt_int(cfg.get("min_round_for_boost")),
            min_known_for_boost=_opt_float(cfg.get("min_known_for_boost")),
            occupied_cell_rate_scale=bool(cfg.get("occupied_cell_rate_scale", False)),
            clue_bid_mult=float(cfg.get("clue_bid_mult", 1.0)),
            clue_bid_high_score=float(cfg.get("clue_bid_high_score", 95.0)),
            nangong_exclude_dark_precious=bool(
                cfg.get("nangong_exclude_dark_precious", True)
            ),
            nangong_dark_rate_floor=float(cfg.get("nangong_dark_rate_floor", 0.50)),
            nangong_big_box_boost=float(cfg.get("nangong_big_box_boost", 0.0)),
            wanzhou_lock_std_threshold=float(
                cfg.get("wanzhou_lock_std_threshold", 380000.0)
            ),
            wanzhou_lock_safety_boost=float(
                cfg.get("wanzhou_lock_safety_boost", 0.0)
            ),
            promote_multi_high_rar_outlines=bool(
                cfg.get("promote_multi_high_rar_outlines", False)
            ),
        )
    return out


def _parse_valuation_params(raw: dict) -> ValuationParams:
    raw = raw or {}
    modes = dict(DEFAULT_MID_RISK_MODES)
    raw_modes = raw.get("mid_risk_modes")
    if isinstance(raw_modes, dict):
        for key, cfg in raw_modes.items():
            if not isinstance(cfg, dict):
                continue
            base = modes.get(key, DEFAULT_MID_RISK_MODES["conservative"])
            modes[key] = MidRiskConfig(
                safety_boost=float(cfg.get("safety_boost", base.safety_boost)),
                std_k=float(cfg.get("std_k", base.std_k)),
                tol_lo=float(cfg.get("tol_lo", base.tol_lo)),
                tol_hi=float(cfg.get("tol_hi", base.tol_hi)),
                min_known_for_boost=float(
                    cfg.get("min_known_for_boost", base.min_known_for_boost)
                ),
                min_round_for_boost=int(
                    cfg.get("min_round_for_boost", base.min_round_for_boost)
                ),
                big_win_target=float(cfg.get("big_win_target", base.big_win_target)),
                use_aggressive_branch=bool(
                    cfg.get("use_aggressive_branch", base.use_aggressive_branch)
                ),
            )
    sat_cells = raw.get("miyabi_r3_sz_saturation_cells")
    return ValuationParams(
        account_miss_z_for_conservation=bool(
            raw.get("account_miss_z_for_conservation", False)
        ),
        miyabi_r3_sz_saturation_cells=(
            float(sat_cells) if sat_cells is not None else None
        ),
        miyabi_r3_sz_saturation_slope=float(
            raw.get("miyabi_r3_sz_saturation_slope", 0.0)
        ),
        miyabi_r3_sz_saturation_floor=float(
            raw.get("miyabi_r3_sz_saturation_floor", 1.0)
        ),
        miyabi_r2_exp_occ_cap_mid=float(raw.get("miyabi_r2_exp_occ_cap_mid", 106.0)),
        unk_std_factor=float(raw.get("unk_std_factor", 0.36)),
        unk_std_factor_s_known=float(raw.get("unk_std_factor_s_known", 0.22)),
        p15_z_score=float(raw.get("p15_z_score", 1.05)),
        rebate_opportunity_rate=float(raw.get("rebate_opportunity_rate", 0.0)),
        rebate_opportunity_cap=float(raw.get("rebate_opportunity_cap", 250000.0)),
        mid_risk_modes=modes,
        agent_profiles=_parse_agent_profiles(raw.get("agent_profiles") or {}),
    )


def load_strategy_file(path: Path) -> StrategyProfile:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"策略配置必须是 JSON 对象：{path}")
    sid = str(data.get("id") or path.stem).strip()
    if not sid:
        raise ValueError(f"策略配置缺少 id：{path}")
    raw_tiers = data.get("tiers") or {}
    tiers = {
        "mid": _parse_tier_rule("mid", raw_tiers.get("mid") or {}, MID_RULE),
        "vip": _parse_tier_rule("vip", raw_tiers.get("vip") or {}, VIP_RULE),
    }
    raw_target_tier = str(data.get("target_tier") or "").strip().lower()
    if raw_target_tier in ("mid", "vip"):
        target_tier: Optional[str] = raw_target_tier
    else:
        name_str = str(data.get("name") or sid)
        if "富豪场" in name_str:
            target_tier = "vip"
        elif "新贵场" in name_str:
            target_tier = "mid"
        else:
            target_tier = None
    return StrategyProfile(
        id=sid,
        name=str(data.get("name") or sid),
        desc=str(data.get("desc") or ""),
        updated_at=str(data.get("updated_at") or ""),
        tiers=tiers,
        valuation=_parse_valuation_params(data.get("valuation") or {}),
        engine=str(data.get("engine") or "legacy").strip() or "legacy",
        target_tier=target_tier,
        exact_calc=dict(data.get("exact_calc") or {}) if isinstance(data.get("exact_calc"), dict) else None,
        source_path=path,
    )


def default_strategies_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "strategies"


def load_strategies(*directories: Optional[Path]) -> Dict[str, StrategyProfile]:
    """Load all *.json strategy profiles from one or more directories.

    Later directories override earlier ones when strategy IDs collide.
    Always ensures DEFAULT_STRATEGY_ID exists.
    """
    profiles: Dict[str, StrategyProfile] = {}
    search_dirs = [d for d in directories if d is not None]
    if not search_dirs:
        search_dirs = [default_strategies_dir()]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                profile = load_strategy_file(path)
                profiles[profile.id] = profile
            except (OSError, ValueError, TypeError) as error:
                logger.warning("跳过无效策略文件 %s：%s", path, error)
    if DEFAULT_STRATEGY_ID not in profiles:
        profiles[DEFAULT_STRATEGY_ID] = default_strategy_profile()
    return dict(sorted(profiles.items()))
