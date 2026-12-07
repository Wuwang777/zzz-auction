'''
绝区零「拍卖大亨」场次规则独立配置模块
将「新贵场 (mid)」与「富豪场 (vip)」的所有经济参数、掉落先验、出价阶梯、线索竞拍上限分开存储，
避免不同场次的规则混杂在估值逻辑中，后续也可直接按场次独立微调。
'''

from dataclasses import dataclass
from typing import Dict, Tuple
from . import settings as build_config

@dataclass(frozen=True)
class TierRule:
    key: str
    name: str
    entry_fee: int
    start_bid: int
    bid_step: int
    default_cell_ev: float
    ref_box_ev: float
    value_power: float
    rarity_value_power: Dict[str, float]
    rarity_prior: Dict[str, float]
    p_box_has_z: float
    miyabi_r3_sz_cell_ev: float
    miyabi_r2_asz_cell_ev: float
    z_cell_ev: float
    s_cell_ev: float
    a_cell_ev: float
    safety_miyabi_r3: Tuple[float, float]
    safety_general: Tuple[float, float]
    clue_caps: Tuple[int, int, int, int]
    clue_hard_max: int

    def get_value_power(self, rarity: str) -> float:
        return self.rarity_value_power.get(rarity, self.value_power)

    def next_valid_bid(self, cur_max: int, detected_step: int = 0) -> int:
        '''计算最终拍卖阶段下一口合法出价（无人出价时为起拍价 start_bid，而非 bid_step）'''

        if cur_max <= 0:
            return self.start_bid
        step = detected_step if detected_step >= 100000 else self.bid_step
        return cur_max + step

    def snap_max_bid(self, raw_cap: float, detected_step: int = 0) -> int:
        '''将保守估值上限向下对齐到该场次的合法出价阶梯: start_bid + k * bid_step'''

        step = detected_step if detected_step >= 100000 else self.bid_step
        start = self.start_bid if step == self.bid_step else step
        if raw_cap < start:
            return 0
        k = int((raw_cap - start) // step)
        return start + k * step

    def clue_max_bid(self, score: float, cur_bid: int = 0, next_bid: int = 0, ev_total: float = 0.0) -> int:
        '''结合场次基准、当前盲盒估值规模与该条线索自身的加价步长，计算合理的线索竞拍上限'''

        if score <= 15:
            return 0
        c65, c45, c28, c16 = self.clue_caps
        if score >= 65:
            base = c65 + min(1.0, (score - 65.0) / 30.0) * (c65 * 0.25)
        elif score >= 45:
            base = c45 + (score - 45.0) / 20.0 * (c65 - c45) * 0.75
        elif score >= 28:
            base = c28 + (score - 28.0) / 17.0 * (c45 - c28) * 0.75
        else:
            base = c16
        if ev_total > 0 and self.ref_box_ev > 0:
            ev_mult = max(0.75, min(1.35, ev_total / self.ref_box_ev))
            base *= ev_mult
        raw = min(float(self.clue_hard_max), base)
        clue_step = next_bid - cur_bid if next_bid and next_bid > cur_bid else 0
        if clue_step >= 200:
            if raw < next_bid and cur_bid == 0:
                return 0
            if raw >= cur_bid:
                k = int((raw - cur_bid) // clue_step)
                snapped = cur_bid + k * clue_step
                return max(0, snapped)
        return int(round(raw / 100.0)) * 100


MID_RULE = TierRule(
    key='mid',
    name='新贵场',
    entry_fee=50000,
    start_bid=250000,
    bid_step=250000,
    default_cell_ev=31500.0,
    ref_box_ev=3900000.0,
    value_power=0.35,
    rarity_value_power={'Z': 0.72, 'S': 0.22, 'A': 0.1, 'B': 0.55, 'C': 0.55},
    rarity_prior={'Z': 0.045, 'S': 0.205, 'A': 0.32, 'B': 0.24, 'C': 0.19},
    p_box_has_z=0.43,
    miyabi_r3_sz_cell_ev=124000.0,
    miyabi_r2_asz_cell_ev=62000.0,
    z_cell_ev=295000.0,
    s_cell_ev=105000.0,
    a_cell_ev=35000.0,
    safety_miyabi_r3=(0.89, 0.14),
    safety_general=(0.86, 0.22),
    clue_caps=(13000, 8500, 5000, 2500),
    clue_hard_max=18000,
)
VIP_RULE = TierRule(
    key='vip',
    name='富豪场',
    entry_fee=100000,
    start_bid=600000,
    bid_step=500000,
    default_cell_ev=51500.0,
    ref_box_ev=6200000.0,
    value_power=0.55,
    rarity_value_power={'Z': 0.95, 'S': 0.34, 'A': 0.2, 'B': 0.55, 'C': 0.55},
    rarity_prior={'Z': 0.05, 'S': 0.29, 'A': 0.34, 'B': 0.17, 'C': 0.15},
    p_box_has_z=0.89,
    miyabi_r3_sz_cell_ev=122000.0,
    miyabi_r2_asz_cell_ev=60000.0,
    z_cell_ev=310000.0,
    s_cell_ev=103400.0,
    a_cell_ev=33000.0,
    safety_miyabi_r3=(0.915, 0.15),
    safety_general=(0.895, 0.2),
    clue_caps=(24000, 15500, 9500, 5000),
    clue_hard_max=32000,
)
TIER_RULES: Dict[str, TierRule] = {'mid': MID_RULE, 'vip': VIP_RULE}

def get_tier_rule(tier: str) -> TierRule:
    if build_config.MID_ONLY:
        return MID_RULE
    return TIER_RULES.get(tier, MID_RULE)

def infer_tier_from_state(state: dict):
    '''根据画面上的客观数值自动识别场次（大厅入场费、第1轮起商店线索单价、最终拍卖加价阶梯）：
    - 商店线索单价 ≥ 5,500 (如 6,000) → 必为富豪场；1,500 ~ 4,500 (如 3,000) → 必为新贵场
    - 最终拍卖加价按钮为 +500,000 或存在非 25万整数倍出价 (如 60万/110万) → 必为富豪场；+250,000 → 新贵场
    '''

    if not state:
        return None
    if state.get('lobby_tier') in ('vip', 'mid'):
        return state['lobby_tier']
    st = state.get('stage')
    if st == 'buy':
        prices = [c.get('price') for c in state.get('clues') or [] if c.get('price')]
        if any(p >= 5500 for p in prices):
            return 'vip'
        if prices:
            if all(1500 <= p <= 4500 for p in prices):
                return 'mid'
        return None
    if st == 'final_bid':
        step = state.get('bid_step')
        if step == 500000:
            return 'vip'
        bids = [b for b in state.get('bids') or [] if b and b > 0]
        if any(b % 250000 != 0 for b in bids):
            return 'vip'
        if step == 250000:
            return 'mid'
    return None
