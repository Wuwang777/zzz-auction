'''
绝区零 拍卖小游戏 —— 估值与决策引擎 (v14)
核心特性：
  1. 新贵场 (mid) / 富豪场 (vip) 规则完全解耦（见 tier_rules.py），支持分稀有度精确价格权重指数 α_r
  2. 支持 1080p 原图明牌精确查价 + 50丁尼粒度精确子集和位图 DP（将整数/小数均价与总和唯一反推为隐式明牌）
  3. 严格零重算守恒体系：全局 S/Z 总价值精确替换、全量灰块(U)先验 Z 份额抵扣、暗处紧空间 S 尺寸条件化估值、est_low 全线索去重
  4. P15 尾部风控硬顶 + 右偏高弹性博弈策略：默认把霉运局单局亏损锁在 ~60万以内，仅在大概率博大胜时放宽至 90万
'''

import math
from collections import defaultdict
from functools import lru_cache
from time import monotonic

from . import settings as build_config, tier_rules
from .settings import FINAL_BID_SNIPE_SECONDS
from .agents import AGENT_NAMES, DEFAULT_AGENT, ELLEN_COLLECTION_CAT, NANGONG_PRECIOUS_CATS
from .exact_calc_engine import (
    evaluate_exact_calc,
    evaluate_exact_calc_offers,
    exact_calc_clue_max_bid,
    role_clue_score_adjust,
)
from .catalog import CATEGORIES, RARITY_ORDER
from .clues import parse_text_clues, score_clue
from .strategies import DEFAULT_STRATEGY_ID, StrategyProfile, default_strategy_profile, load_strategies


TOP_VALUE_SOFT_FLOOR = 900000
LOSS_TOL_BASE = 600000.0
LOSS_TOL_BIG = 900000.0
BIG_WIN_PROFIT = 1000000.0


def _solve_avg_exact_total(avg_val: float, has_dec: bool, min_n: int, max_n: int, min_unit_v: int, max_unit_v: int):
    '''利用图鉴所有藏品价值均为 50 的整数倍这一不变量，从均价（尤其带小数位或尾数5）精确反推件数 N 与总价值 T'''

    if max_n < max(1, min_n) or avg_val <= 0:
        return []
    valid = []
    for n in range(max(1, min_n), max_n + 1):
        tot50 = int(round(avg_val * n / 50.0)) * 50
        if tot50 < n * min_unit_v or tot50 > n * max_unit_v:
            continue
        if has_dec:
            if not abs(round(tot50 / n, 2) - round(avg_val, 2)) <= 0.012:
                continue
            valid.append((n, tot50))
        else:
            if not abs(tot50 / n - round(avg_val)) < 1e-6:
                continue
            valid.append((n, tot50))
    return valid


@lru_cache(maxsize=2048)
def _subset_sum_filter_avg_cached(avg_f: float, has_dec: bool, def_v50_lists: tuple, pool_v50s: tuple, max_rem: int):
    base_n = len(def_v50_lists)
    # Precompute all valid (rem, n, tot50_val, target_bit) targets up front.
    # If pool_v50s is empty, the original loop breaks after rem == 0.
    eff_max_rem = max_rem if pool_v50s else 0
    avg_r2 = round(avg_f, 2) if has_dec else 0.0
    avg_r0 = round(avg_f) if not has_dec else 0
    targets = {}
    max_rem_needed = -1
    max_target_bit = -1
    for rem in range(0, eff_max_rem + 1):
        n = base_n + rem
        if n >= 1:
            tot50_val = int(round(avg_f * n / 50.0)) * 50
            if tot50_val >= 0:
                ok_avg = abs(round(tot50_val / n, 2) - avg_r2) <= 0.012 if has_dec else abs(tot50_val / n - avg_r0) < 1e-6
                if ok_avg:
                    tb = tot50_val // 50
                    targets[rem] = (n, tot50_val, tb)
                    max_rem_needed = rem
                    if tb > max_target_bit:
                        max_target_bit = tb
    if max_target_bit < 0:
        return (), None

    mask = (1 << (max_target_bit + 1)) - 1
    dp = 1
    for v50s in def_v50_lists:
        nxt = 0
        for v50 in v50s:
            if v50 <= max_target_bit:
                nxt |= dp << v50
        dp = nxt & mask
        if not dp:
            return (), None

    pool_fit = tuple(v for v in pool_v50s if v <= max_target_bit)
    valid = []
    dp_cur = dp
    for rem in range(0, max_rem_needed + 1):
        tgt = targets.get(rem)
        if tgt is not None:
            n, tot50_val, target_bit = tgt
            if (dp_cur >> target_bit) & 1:
                valid.append((n, tot50_val))
        if rem < max_rem_needed:
            if not pool_fit:
                break
            nxt = 0
            for v50 in pool_fit:
                nxt |= dp_cur << v50
            dp_cur = nxt & mask
            if not dp_cur:
                break

    pruned = None
    if len(valid) == 1 and base_n > 0:
        n_sol, tot_sol = valid[0]
        rem_sol = n_sol - base_n
        target_bit = tot_sol // 50
        target_mask = (1 << (target_bit + 1)) - 1
        extra_dp = 1
        if rem_sol > 0:
            pool_t = tuple(v for v in pool_fit if v <= target_bit)
            for _ in range(rem_sol):
                nxt = 0
                for v50 in pool_t:
                    nxt |= extra_dp << v50
                extra_dp = nxt & target_mask
        # Prefix DP: prefix[i] = extra_dp convolved with def_v50_lists[0..i-1], masked to target_bit
        prefix = [extra_dp] * base_n
        cur_p = extra_dp
        for j in range(base_n - 1):
            nxt = 0
            for v50 in def_v50_lists[j]:
                if v50 <= target_bit:
                    nxt |= cur_p << v50
            cur_p = nxt & target_mask
            prefix[j + 1] = cur_p
        pruned_list = []
        for idx_p in range(base_n):
            v50s_cur = def_v50_lists[idx_p]
            if len(v50s_cur) == 1:
                # Since valid is non-empty, the sole candidate is guaranteed feasible
                pruned_list.append(frozenset((v50s_cur[0] * 50,)))
                continue
            dp_other = prefix[idx_p]
            for j in range(idx_p + 1, base_n):
                nxt = 0
                for v50 in def_v50_lists[j]:
                    if v50 <= target_bit:
                        nxt |= dp_other << v50
                dp_other = nxt & target_mask
            allowed_vals = frozenset(
                v50 * 50 for v50 in v50s_cur
                if target_bit >= v50 and ((dp_other >> (target_bit - v50)) & 1)
            )
            pruned_list.append(allowed_vals)
        pruned = tuple(pruned_list)
    return tuple(valid), pruned


def _subset_sum_filter_avg(avg_f: float, has_dec: bool, def_cand_lists, extra_pool_vals, max_extra_n: int):
    '''基于 50 丁尼粒度的精确整数位图子集和求解器 (<0.1ms)：
    不仅校验平均值小数位，还严格检验棋盘各件候选集 + 暗处允许池能否真正凑出总和 tot50（如 650,350×2=1,300,700=130万+700），
    并在唯一解时反向剪除所有无法参与凑出 tot50 的候选值，直接锁死隐式明牌！
    '''

    if avg_f <= 0:
        return [], None
    def_v50_lists = []
    for clist in def_cand_lists:
        v50s = tuple(sorted({int(v) // 50 for v in clist if v > 0}))
        if not v50s:
            return [], None
        def_v50_lists.append(v50s)
    pool_v50s = tuple(sorted({int(v) // 50 for v in extra_pool_vals if v > 0}))
    max_rem = max(0, int(max_extra_n))
    valid, pruned = _subset_sum_filter_avg_cached(
        float(avg_f), bool(has_dec), tuple(def_v50_lists), pool_v50s, max_rem
    )
    return list(valid), ([set(s) for s in pruned] if pruned is not None else None)


class ValuationEngine:
    def __init__(self, items, read_history, *, conditional_dark_value=False, strategies=None, strategy_id=DEFAULT_STRATEGY_ID):
        self.all_items = []
        self.by_rst = defaultdict(list)
        self.by_rt = defaultdict(list)
        self.by_rs = defaultdict(list)
        self.by_r = defaultdict(list)
        self.by_st = defaultdict(list)
        self.by_s = defaultdict(list)
        self.by_cells = defaultdict(list)
        self.by_val = defaultdict(list)
        self._load_items(items)
        self._read_history = read_history
        self.conditional_dark_value = conditional_dark_value
        self.strategies = dict(strategies) if strategies else load_strategies()
        if DEFAULT_STRATEGY_ID not in self.strategies:
            self.strategies[DEFAULT_STRATEGY_ID] = default_strategy_profile()
        self.strategy_id = strategy_id if strategy_id in self.strategies else DEFAULT_STRATEGY_ID
        self.strategy: StrategyProfile = self.strategies[self.strategy_id]
        self.cell_ev_by_tier = {t: self._load_cell_ev(t) for t in ('mid', 'vip')}

    def list_strategies(self):
        return list(self.strategies.values())

    def set_strategy(self, strategy_id: str) -> StrategyProfile:
        if strategy_id not in self.strategies:
            raise KeyError(f"未知策略配置：{strategy_id}")
        self.strategy_id = strategy_id
        self.strategy = self.strategies[strategy_id]
        self.cell_ev_by_tier = {t: self._load_cell_ev(t) for t in ('mid', 'vip')}
        return self.strategy

    def get_tier_rule(self, tier='mid'):
        return self.strategy.get_tier_rule(tier)

    def _load_items(self, items):
        rars_by_val = defaultdict(set)
        s_vals = set()
        s_cells = set()
        cands_rst = defaultdict(list)
        cands_rs = defaultdict(list)
        cands_rt = defaultdict(list)
        cands_r = defaultdict(list)
        cands_st = defaultdict(list)
        cands_s = defaultdict(list)
        for item in items:
            r, t, v, w, h = item.rarity, item.category, item.value, item.width, item.height
            cells = w * h
            self.all_items.append(dict(idx=item.idx, rarity=r, type=t, value=v, w=w, h=h, cells=cells))
            self.by_rst[r, w, h, t].append(v)
            self.by_rt[r, t].append(v)
            self.by_rs[r, w, h].append((t, v))
            self.by_r[r].append((t, v))
            self.by_st[w, h, t].append((r, v))
            self.by_s[w, h].append((r, t, v))
            self.by_cells[cells].append((r, t, v))
            self.by_val[v].append(cells)
            rars_by_val[v].add(r)
            if r == 'S':
                s_vals.add(v)
                s_cells.add(cells)
            tup = (r, t, v, cells)
            cands_rst[r, w, h, t].append(tup)
            cands_rs[r, w, h].append(tup)
            cands_rt[r, t].append((r, t, v))
            cands_r[r].append((r, t, v))
            cands_st[w, h, t].append(tup)
            cands_s[w, h].append(tup)
        self._rars_by_val = {v: frozenset(rs) for v, rs in rars_by_val.items()}
        self._s_vals = frozenset(s_vals)
        self._s_cells = frozenset(s_cells)
        self._cands_rst = dict(cands_rst)
        self._cands_rs = dict(cands_rs)
        self._cands_rt = dict(cands_rt)
        self._cands_r = dict(cands_r)
        self._cands_st = dict(cands_st)
        self._cands_s = dict(cands_s)
        self._min_by_cat = {
            c_name: min((r_it['value'] for r_it in self.all_items if r_it['type'] == c_name), default=300)
            for c_name in CATEGORIES
        }
        self._min_by_rar = {
            rr: min((v for _, v in self.by_r.get(rr, [])), default=300)
            for rr in 'ZSABC'
        }
        self._min_by_size = {
            k_c: min((v for _, _, v in self.by_cells.get(k_c, [])), default=300)
            for k_c in range(1, 13)
        }
        self._rem_cat_rate_cache = {}
        self._val_pow_cache = {}

    def _load_cell_ev(self, tier='mid'):
        '''按场次分开读取历史真实盲盒每格均价，互不污染'''

        rule = self.get_tier_rule(tier)
        default_ev = rule.default_cell_ev
        vals = []
        try:
            for rec in self._read_history():
                if rec.get('tier', 'mid') != tier:
                    continue
                if tier == 'mid':
                    if (rec.get('match_id') or '') < 'match_20261205_000000':
                        continue
                bv = rec.get('box_value')
                if bv:
                    if 100000 <= bv <= 50000000:
                        vals.append(bv / 120.0)
        except Exception:
            pass
        if len(vals) >= 4:
            return sum(vals) / len(vals)
        if vals:
            return (default_ev * 2.0 + sum(vals)) / (2.0 + len(vals))
        return default_ev

    def reload_cell_ev(self, tier='mid'):
        self.cell_ev_by_tier[tier] = self._load_cell_ev(tier)
        return self.cell_ev_by_tier[tier]

    def get_cell_ev(self, tier='mid'):
        return self.cell_ev_by_tier.get(tier, self.get_tier_rule(tier).default_cell_ev)

    def _remaining_category_rate(self, grades, excluded, rule, floor=0.75):
        key = (frozenset(grades), frozenset(excluded), id(rule), floor)
        cached = self._rem_cat_rate_cache.get(key)
        if cached is not None:
            return cached
        value = cells = remaining_value = remaining_cells = 0.0
        for item in self.all_items:
            rarity = item['rarity']
            if rarity not in grades:
                continue
            weight = rule.rarity_prior[rarity] * (
                float(item['value']) ** -rule.get_value_power(rarity)
            ) / len(self.by_r[rarity])
            value += weight * item['value']
            cells += weight * item['cells']
            if item['type'] not in excluded:
                remaining_value += weight * item['value']
                remaining_cells += weight * item['cells']
        if not remaining_cells or not value:
            res = 1.0
        else:
            res = max(floor, min(1.25, (remaining_value / remaining_cells) / (value / cells)))
        if len(self._rem_cat_rate_cache) > 512:
            self._rem_cat_rate_cache.clear()
        self._rem_cat_rate_cache[key] = res
        return res

    @staticmethod
    def _weighted_val(vs, power=1.0):
        '''按场次价格权重指数 α (p ∝ v^-α) 计算稳健期望值：
        - 新贵场 α=1.0 等价于调和平均 N / sum(1/v)
        - 富豪场 α=0.58 反映高价藏品更高的出现率
        '''

        if not vs:
            return 0.0
        ws = [max(1.0, float(v)) ** (-power) for v in vs]
        den = sum(ws)
        if den > 0:
            return sum((w * v for w, v in zip(ws, vs))) / den
        return float(sum(vs) / len(vs))

    def _cat_prob_for_colored(self, item, cat, excluded_cats=None):
        '''计算未显品类的有色块属于指定品类 cat 的条件概率，用于品类总价值线索的无偏残差扣减'''

        if item.get('category') is not None:
            return 1.0 if item['category'] == cat else 0.0
        if excluded_cats and cat in excluded_cats:
            return 0.0
        r, w, h = item['rarity'], item['w'], item['h']
        pool = [(t, v) for t, v in self.by_rs.get((r, w, h), []) if not excluded_cats or t not in excluded_cats]
        if not pool:
            pool = [(t, v) for t, v in self.by_r.get(r, []) if not excluded_cats or t not in excluded_cats]
        if not pool:
            return 0.0
        return sum((1 for t, _ in pool if t == cat)) / float(len(pool))

    def get_item_candidates(self, item, allowed_rarities=None, excluded_cats=None, min_val_floor=0, max_val_ceil=None, max_cells_cap=12):
        '''构造单件藏品在当前约束下的精确图鉴候选集 [(rarity, cat, value, cells), ...]'''

        if item.get('exact_value') is not None:
            ev = int(item['exact_value'])
            return [(item['rarity'], item.get('category'), ev, item['cells'])]
        r, w, h, dashed = item['rarity'], item['w'], item['h'], item['dashed']
        t = item.get('category')
        cands = []
        if r in 'ZSABC':
            if not dashed:
                if t and (r, w, h, t) in self._cands_rst:
                    cands = self._cands_rst[r, w, h, t]
                else:
                    base_rs = self._cands_rs.get((r, w, h))
                    if base_rs:
                        if excluded_cats:
                            cands = [x for x in base_rs if x[1] not in excluded_cats] or base_rs
                        else:
                            cands = base_rs
                    elif t and (r, t) in self._cands_rt:
                        cells = w * h
                        cands = [(r, t, cv, cells) for _, _, cv in self._cands_rt[r, t]]
                    else:
                        cells = w * h
                        if excluded_cats:
                            cands = [(r, ct, cv, cells) for ct, cv in self.by_r[r] if ct not in excluded_cats] or [(r, ct, cv, cells) for ct, cv in self.by_r[r]]
                        else:
                            cands = [(r, ct, cv, cells) for ct, cv in self.by_r[r]]
            else:
                feas_all = item.get('feasible_shapes') or ()
                feas = [sh for sh in feas_all if sh[0] * sh[1] <= max_cells_cap] or feas_all
                if feas:
                    if t:
                        for fw, fh in feas:
                            bucket = self._cands_rst.get((r, fw, fh, t))
                            if bucket:
                                cands.extend(bucket)
                    if not cands:
                        for fw, fh in feas:
                            base_rs = self._cands_rs.get((r, fw, fh))
                            if not base_rs:
                                continue
                            if excluded_cats:
                                filt = [x for x in base_rs if x[1] not in excluded_cats]
                                cands.extend(filt if filt else base_rs)
                            else:
                                cands.extend(base_rs)
                if not cands:
                    if t and (r, t) in self.by_rt:
                        cands = [(r, t, cv, 2) for cv in self.by_rt[r, t]]
                    else:
                        cands = [(r, ct, cv, 2) for ct, cv in self.by_r[r]]
        else:
            if not dashed:
                if t and (w, h, t) in self._cands_st:
                    cands = self._cands_st[w, h, t]
                else:
                    base_s = self._cands_s.get((w, h))
                    if base_s:
                        if excluded_cats:
                            cands = [x for x in base_s if x[1] not in excluded_cats] or base_s
                        else:
                            cands = base_s
            else:
                feas_all = item.get('feasible_shapes') or ()
                feas = [sh for sh in feas_all if sh[0] * sh[1] <= max_cells_cap] or feas_all or ((1, 1),)
                if t:
                    for fw, fh in feas:
                        bucket = self._cands_st.get((fw, fh, t))
                        if bucket:
                            cands.extend(bucket)
                if not cands:
                    for fw, fh in feas:
                        base_s = self._cands_s.get((fw, fh))
                        if not base_s:
                            continue
                        if excluded_cats:
                            cands.extend(x for x in base_s if x[1] not in excluded_cats)
                        else:
                            cands.extend(base_s)
            if allowed_rarities:
                filt = [x for x in cands if x[0] in allowed_rarities]
                if filt:
                    cands = filt
        if min_val_floor > 0:
            filt = [x for x in cands if x[2] >= min_val_floor]
            if filt:
                cands = filt
        if max_val_ceil is not None:
            filt = [x for x in cands if x[2] <= max_val_ceil]
            if filt:
                cands = filt
        return cands

    def _pow_table(self, pwr: float) -> dict:
        tbl = self._val_pow_cache.get(pwr)
        if tbl is None:
            neg_pwr = -pwr
            tbl = {v: max(1.0, float(v)) ** neg_pwr for v in self._rars_by_val}
            self._val_pow_cache[pwr] = tbl
        return tbl

    def eval_candidates_full(self, item, cands, rule=None, custom_u_z_prob=None):
        '''从候选集 [(rr, ct, val, cells)] 计算 (稳健估值, min_v, max_v, 预计额外占黑格数, 价格方差, 灰块含Z概率)'''

        rule = rule or self.get_tier_rule('mid')
        if not cands:
            cev = self.get_cell_ev(rule.key)
            ev0 = cev * item['cells']
            return ev0, 300, 1800000, 1.5 if item.get('dashed') else 0.0, (ev0 * 0.4) ** 2, 0.0
        n_cands = len(cands)
        if n_cands == 1:
            c0 = cands[0]
            v0 = c0[2]
            extra_cells = max(0.0, float(c0[3]) - 1.0) if item.get('dashed') else 0.0
            if item['rarity'] in 'ZSABC':
                return float(v0), v0, v0, extra_cells, 0.0, 0.0
            z_p = 1.0 if c0[0] == 'Z' else 0.0
            return float(v0), v0, v0, extra_cells, 0.0, z_p
        lo = hi = cands[0][2]
        for c in cands:
            v = c[2]
            if v < lo:
                lo = v
            elif v > hi:
                hi = v
        if item.get('dashed'):
            den_c = 0.0
            num_c = 0.0
            vp_map = rule.rarity_value_power
            default_vp = rule.value_power
            pow_cache = self._val_pow_cache
            for c in cands:
                rr_c = c[0]
                pwr_c = vp_map.get(rr_c, default_vp) if vp_map else default_vp
                tbl = pow_cache.get(pwr_c)
                if tbl is None:
                    tbl = self._pow_table(pwr_c)
                v_c = c[2]
                w = tbl.get(v_c)
                if w is None:
                    w = max(1.0, float(v_c)) ** (-pwr_c)
                den_c += w
                num_c += w * c[3]
            extra_cells = max(0.0, num_c / den_c - 1.0) if den_c > 0 else 1.5
        else:
            extra_cells = 0.0
        item_rar = item['rarity']
        if item_rar in 'ZSABC':
            if lo == hi:
                return float(lo), lo, hi, extra_cells, 0.0, 0.0
            pwr = rule.get_value_power(item_rar)
            tbl = self._val_pow_cache.get(pwr)
            if tbl is None:
                tbl = self._pow_table(pwr)
            ws = []
            sw = 0.0
            wv = 0.0
            for c in cands:
                v = c[2]
                w = tbl.get(v)
                if w is None:
                    w = max(1.0, float(v)) ** (-pwr)
                ws.append(w)
                sw += w
                wv += w * v
            ev = wv / sw
            var_num = 0.0
            for w, c in zip(ws, cands):
                d = c[2] - ev
                var_num += w * d * d
            return ev, lo, hi, extra_cells, var_num / sw, 0.0
        by_r = {}
        for rr, _, v, _ in cands:
            lst = by_r.get(rr)
            if lst is None:
                by_r[rr] = [v]
            else:
                lst.append(v)
        if lo == hi:
            z_p = 1.0 if len(by_r) == 1 and 'Z' in by_r else 0.0
            return float(lo), lo, hi, extra_cells, 0.0, z_p
        r_weights = {}
        tot_rw = 0.0
        rp = rule.rarity_prior
        for rr in by_r:
            if custom_u_z_prob is not None and (rr == 'Z' or rr == 'S'):
                rw = custom_u_z_prob if rr == 'Z' else 1.0 - custom_u_z_prob
            else:
                rw = rp.get(rr, 0.1)
            r_weights[rr] = rw
            tot_rw += rw
        tot_rw = tot_rw or 1.0
        ev = 0.0
        r_means, r_vars = {}, {}
        for rr, vs in by_r.items():
            pwr = rule.get_value_power(rr)
            tbl = self._val_pow_cache.get(pwr)
            if tbl is None:
                tbl = self._pow_table(pwr)
            ws = []
            sw = 0.0
            wv = 0.0
            for v in vs:
                w = tbl.get(v)
                if w is None:
                    w = max(1.0, float(v)) ** (-pwr)
                ws.append(w)
                sw += w
                wv += w * v
            m_r = wv / sw
            var_num = 0.0
            for w, v in zip(ws, vs):
                d = v - m_r
                var_num += w * d * d
            v_r = var_num / sw
            r_means[rr], r_vars[rr] = m_r, v_r
            ev += r_weights[rr] / tot_rw * m_r
        var = 0.0
        for rr in by_r:
            d = r_means[rr] - ev
            var += r_weights[rr] / tot_rw * (r_vars[rr] + d * d)
        z_prob = r_weights.get('Z', 0.0) / tot_rw if 'Z' in by_r else 0.0
        return ev, lo, hi, extra_cells, var, z_prob

    def eval_candidates(self, item, cands, rule=None):
        '''兼容接口：返回 (稳健估值, min_v, max_v, 预计额外占黑格数)'''

        ev, lo, hi, extra_cells, _, _ = self.eval_candidates_full(item, cands, rule=rule)
        return ev, lo, hi, extra_cells

    def item_stats(self, item, allowed_rarities=None, rule=None, excluded_cats=None, min_val_floor=0, max_cells_cap=12, max_val_ceil=None):
        '''返回单件已揭示藏品的 (稳健估值, min_v, max_v, 预计额外占黑格数)'''

        cands = self.get_item_candidates(item, allowed_rarities=allowed_rarities, excluded_cats=excluded_cats, min_val_floor=min_val_floor, max_val_ceil=max_val_ceil, max_cells_cap=max_cells_cap)
        return self.eval_candidates(item, cands, rule=rule)

    parse_text_clues = staticmethod(parse_text_clues)

    def evaluate_board(self, state, text_clues=None, agent_mode=DEFAULT_AGENT, max_round=0, tier='mid', risk_mode='conservative', *, conditional_dark_value=None, miyabi_dark_rate=None):
        board = state.get('board')
        if not board:
            return
        if conditional_dark_value is None:
            conditional_dark_value = self.conditional_dark_value
        inferred_tier = tier_rules.infer_tier_from_state(state)
        if build_config.MID_ONLY:
            if tier == 'vip' or inferred_tier == 'vip':
                return
            eff_tier = 'mid'
            if agent_mode not in AGENT_NAMES:
                agent_mode = DEFAULT_AGENT
        else:
            eff_tier = inferred_tier or tier
        if self.strategy.engine == "exact_calc":
            return evaluate_exact_calc(
                self,
                state,
                text_clues=text_clues,
                agent_mode=agent_mode,
                max_round=max_round,
                tier=eff_tier,
                risk_mode=risk_mode,
            )
        rule = self.get_tier_rule(eff_tier)
        vp = self.strategy.valuation
        agent_cfg = vp.get_agent_config(agent_mode)
        facts = self.parse_text_clues(text_clues)
        eff_round = max(max_round, state.get('round_num', 0) if state.get('round_num', 0) <= 4 else 0)
        items = board['items']
        colored_counts = defaultdict(int)
        cells_by_r = defaultdict(int)
        solid_cells_by_r = defaultdict(int)
        dashed_cnt_by_r = defaultdict(int)
        for it in items:
            rr_it = it['rarity']
            colored_counts[rr_it] += 1
            cells_by_r[rr_it] += it['cells']
            if it['dashed']:
                dashed_cnt_by_r[rr_it] += 1
            else:
                solid_cells_by_r[rr_it] += it['cells']
        notes = []
        clue_impacts = []
        nangong_large_cnt = 0
        agent_skill = state.get('agent_skill') or {}
        if agent_mode == 'kafka' and agent_skill.get('z_count') is not None:
            facts['rarity_count'].setdefault('Z', int(agent_skill['z_count']))
            facts['z_count'] = facts['rarity_count']['Z']
            notes.append(f"卡芙卡:Z={facts['z_count']}")
        if agent_mode == 'ellen':
            if eff_round >= 2:
                facts['cat_outline_cats'].add(ELLEN_COLLECTION_CAT)
                notes.append('艾莲:收藏全轮廓')
            if eff_round >= 3:
                facts['known_rc_cats'].add(ELLEN_COLLECTION_CAT)
        if agent_mode == 'ye_shunguang' and agent_skill.get('revealed_cats'):
            facts['known_ro_cats'].update(c for c in agent_skill['revealed_cats'] if c in CATEGORIES)
        if agent_mode == 'nicole' and agent_skill.get('revealed_rc_cats'):
            facts['known_rc_cats'].update(c for c in agent_skill['revealed_rc_cats'] if c in CATEGORIES)
        if agent_mode == 'nangong_yu':
            facts['cat_outline_cats'].update(NANGONG_PRECIOUS_CATS)
            nangong_large_cnt = sum(
                1 for it in items
                if not it['dashed'] and it['cells'] >= 6 and (
                    it.get('category') in NANGONG_PRECIOUS_CATS
                    or (it.get('category') is None and it['rarity'] == 'U')
                )
            )
            notes.append('南宫羽:贵重全轮廓')
            if nangong_large_cnt >= 2:
                notes.append(f'南宫羽重器×{nangong_large_cnt}')
        for sv_chk, _ in facts['single_values']:
            rars_sv = self._rars_by_val.get(sv_chk, frozenset())
            if rars_sv == {'Z'} and facts['max_rarity'] is None:
                facts['max_rarity'] = 'Z'
            elif sv_chk in facts['top_rar_values'] and 'Z' in rars_sv and facts['top_rarity_cells'] is not None:
                trc_chk = facts['top_rarity_cells']
                s_ok = sv_chk in self._s_vals and trc_chk in self._s_cells
                if not s_ok and facts['max_rarity'] is None:
                    facts['max_rarity'] = 'Z'
        full_info_items = [it for it in items if it.get('exact_value') is not None]
        global_val_cap = None
        if facts['shown_max_rar_full'] and full_info_items:
            top_full_r = max(full_info_items, key=(lambda x: RARITY_ORDER.get(x['rarity'], -1)))['rarity']
            if facts['max_rarity'] is None or RARITY_ORDER[top_full_r] < RARITY_ORDER[facts['max_rarity']]:
                facts['max_rarity'] = top_full_r
                if top_full_r != 'Z':
                    facts['rarity_count'].setdefault('Z', 0)
                    facts['z_count'] = facts['rarity_count']['Z']
                clue_impacts.append(f'最高品质明牌已揭 → 全场最高品质锁定为 {top_full_r}')
        if facts['shown_max_val_full'] and full_info_items:
            global_val_cap = max((int(it['exact_value']) for it in full_info_items))
            clue_impacts.append(f'最高价值明牌已揭 → 全场单品上限锁定 ≤ {global_val_cap / 10000:.1f}万')
        if facts['max_rarity'] is None and facts['rarity_count'].get('Z') is None:
            if colored_counts['Z'] == 0:
                z_possible_solid_u = [it for it in items
                     if it['rarity'] == 'U'
                     if not it['dashed']
                     if self.get_item_candidates(it, allowed_rarities={'Z'})]
                if (facts['top_rar_quality_shown'] or facts['high_rar_outline'] > 0) and not z_possible_solid_u:
                    top_seen = max((it['rarity'] for it in items if it['rarity'] in 'SABC'), key=(lambda r: RARITY_ORDER.get(r, -1)), default='S')
                    facts['max_rarity'] = top_seen
                    facts['rarity_count']['Z'] = 0
                    facts['z_count'] = 0
                    notes.append(f'最高品质={top_seen}')
                    clue_impacts.append(f'最高品质藏品已圈出且场上无红Z/可能Z灰块 → 本局最高为 {top_seen}（Z=0）')
        allowed_u = set('ZSABC')
        if agent_mode == 'miyabi':
            if eff_round >= 1:
                allowed_u.discard('C')
            if eff_round >= 2:
                allowed_u.discard('B')
            if eff_round >= 3:
                allowed_u.discard('A')
        if facts['max_rarity'] in RARITY_ORDER:
            max_ord = RARITY_ORDER[facts['max_rarity']]
            for rr, ord_v in RARITY_ORDER.items():
                if ord_v > max_ord:
                    allowed_u.discard(rr)
        for rr, tot_n in facts['rarity_count'].items():
            if colored_counts[rr] >= tot_n:
                allowed_u.discard(rr)
        for rr, tot_c in facts['rarity_cells'].items():
            if solid_cells_by_r[rr] + dashed_cnt_by_r[rr] >= tot_c:
                allowed_u.discard(rr)
        for rr in facts['rar_outlines_shown']:
            pass
        dark_allowed_rars = set(allowed_u)
        for rr in facts['rar_outlines_shown']:
            dark_allowed_rars.discard(rr)
        excl_solid_colored = set(facts['full_cats']) | set(facts['known_rc_cats'])
        excl_u_solid = excl_solid_colored | set(facts['known_ro_cats'])
        excl_dashed = excl_u_solid | set(facts['cat_outline_cats'])
        max_cells_cap = 12
        if facts['shown_big_full'] and full_info_items:
            max_cells_cap = min(max_cells_cap, max((it['cells'] for it in full_info_items)))
        for bv_clue in facts['big_item_vals']:
            possible_cells = self.by_val.get(bv_clue)
            if possible_cells:
                max_cells_cap = min(max_cells_cap, max(possible_cells))
        if items and max_cells_cap < 12:
            max_cells_cap = max(max_cells_cap, max((it['cells'] for it in items)))
        rar_dashed_cell_cap = {}
        for rr, tot_c in facts['rarity_cells'].items():
            rem_budget = tot_c - solid_cells_by_r[rr] - max(0, dashed_cnt_by_r[rr] - 1)
            rar_dashed_cell_cap[rr] = max(1, rem_budget)
        u_indices = [idx for idx, it in enumerate(items) if it['rarity'] == 'U']
        u_solid_indices = [idx for idx in u_indices if not items[idx]['dashed']]
        item_cands = {}
        initial_cand_sizes = {}
        exact_cnt = 0
        exact_sum = 0
        for idx, it in enumerate(items):
            if it.get('exact_value') is not None:
                exact_cnt += 1
                exact_sum += int(it['exact_value'])
            rr_it = it['rarity']
            if rr_it in 'ZSABC':
                excl_set = excl_dashed if it['dashed'] else excl_solid_colored
                c_cap = min(max_cells_cap, rar_dashed_cell_cap.get(rr_it, 12)) if it['dashed'] else max_cells_cap
                cands = self.get_item_candidates(it, allowed_rarities=None, excluded_cats=excl_set, max_val_ceil=global_val_cap, max_cells_cap=c_cap)
            else:
                excl_set = excl_dashed if it['dashed'] else excl_u_solid
                if agent_mode == 'nangong_yu' and not it['dashed'] and it.get('category') is None:
                    non_precious = set(CATEGORIES) - set(NANGONG_PRECIOUS_CATS)
                    prec_cands = self.get_item_candidates(
                        it,
                        allowed_rarities=allowed_u,
                        excluded_cats=excl_set | non_precious,
                        max_val_ceil=global_val_cap,
                        max_cells_cap=max_cells_cap,
                    )
                    cands = prec_cands or self.get_item_candidates(
                        it,
                        allowed_rarities=allowed_u,
                        excluded_cats=excl_set,
                        max_val_ceil=global_val_cap,
                        max_cells_cap=max_cells_cap,
                    )
                else:
                    cands = self.get_item_candidates(it, allowed_rarities=allowed_u, excluded_cats=excl_set, max_val_ceil=global_val_cap, max_cells_cap=max_cells_cap)
            item_cands[idx] = cands
            initial_cand_sizes[idx] = len(set((c[2] for c in cands)))
        zc_tot_cells = facts['rarity_cells'].get('Z')
        z_board_idxs = [i for i, it in enumerate(items) if it['rarity'] == 'Z' and item_cands[i]]
        if zc_tot_cells is not None and z_board_idxs:
            if len(z_board_idxs) >= 2 or (
                facts['rarity_count'].get('Z') is not None and len(z_board_idxs) >= facts['rarity_count']['Z']
            ):
                if len(z_board_idxs) == 1:
                    i0 = z_board_idxs[0]
                    f0 = [c for c in item_cands[i0] if c[3] == zc_tot_cells]
                    if f0:
                        item_cands[i0] = f0
                elif len(z_board_idxs) == 2:
                    i0, i1 = z_board_idxs[0], z_board_idxs[1]
                    sz0 = {c[3] for c in item_cands[i0]}
                    sz1 = {c[3] for c in item_cands[i1]}
                    ok0 = {a for a in sz0 if zc_tot_cells - a in sz1}
                    ok1 = {b for b in sz1 if zc_tot_cells - b in sz0}
                    f0 = [c for c in item_cands[i0] if c[3] in ok0]
                    f1 = [c for c in item_cands[i1] if c[3] in ok1]
                    if f0:
                        item_cands[i0] = f0
                    if f1:
                        item_cands[i1] = f1
        dark_excluded_cats_early = set(excl_dashed)
        eff_cat_total = dict(facts['cat_total'])
        exact_cat_counts = {}
        multi_cat_avg = {}
        for cat, (avg_f, has_dec) in facts['cat_avg_info'].items():
            def_cat_idxs = [i for i, it in enumerate(items) if it.get('category') == cat]
            if cat in facts['full_cats'] | facts['known_rc_cats'] and def_cat_idxs:
                n_c = len(def_cat_idxs)
                t_c = int(round(avg_f * n_c / 50.0)) * 50
                eff_cat_total.setdefault(cat, t_c)
                exact_cat_counts[cat] = n_c
                continue
            other_board_vals = {
                c[2] for i, it in enumerate(items) if i not in def_cat_idxs and it.get('category') is None
                for c in item_cands[i] if c[1] == cat
            }
            other_board_cap = sum(
                1 for i, it in enumerate(items) if i not in def_cat_idxs and it.get('category') is None
                and any(c[1] == cat for c in item_cands[i])
            )
            dark_vals = {r_it['value'] for r_it in self.all_items if r_it['type'] == cat if r_it['rarity'] in dark_allowed_rars} if cat not in dark_excluded_cats_early else set()
            dark_cap = max(0, board['unknown_cells'] // 2) if cat not in dark_excluded_cats_early else 0
            valid_c, pruned_c = _subset_sum_filter_avg(avg_f, has_dec, [[c[2] for c in item_cands[i]] for i in def_cat_idxs], other_board_vals | dark_vals, min(13 - len(def_cat_idxs), other_board_cap + dark_cap))
            if len(valid_c) == 1:
                n_c, t_c = valid_c[0]
                eff_cat_total.setdefault(cat, t_c)
                exact_cat_counts[cat] = n_c
                if pruned_c:
                    for ipos, i_it in enumerate(def_cat_idxs):
                        filt = [c for c in item_cands[i_it] if c[2] in pruned_c[ipos]]
                        if filt:
                            item_cands[i_it] = filt
                clue_impacts.append(f'{cat}均价 {avg_f:g} → 反推精确 {n_c} 件 / 总值 {t_c / 10000:.2f}万')
                continue
            elif len(valid_c) > 1 and cat not in eff_cat_total:
                multi_cat_avg[cat] = avg_f, valid_c
        eff_rarity_total = dict(facts['rarity_total'])
        for rr, (avg_f, has_dec) in facts['rarity_avg_info'].items():
            rr_idxs = [i for i, it in enumerate(items) if it['rarity'] == rr]
            all_rr_vis = agent_mode == 'miyabi' and (rr == 'C' and eff_round >= 1 or rr == 'B' and eff_round >= 2 or rr == 'A' and eff_round >= 3) or facts['rarity_count'].get(rr) is not None
            if all_rr_vis:
                n_r = facts['rarity_count'].get(rr) if facts['rarity_count'].get(rr) is not None else len(rr_idxs)
                if n_r > 0:
                    eff_rarity_total.setdefault(rr, int(round(avg_f * n_r / 50.0)) * 50)
        exact_size_totals = {}
        for k_c, (avg_f, has_dec) in facts['size_avg_info'].items():
            solid_k = [i for i, it in enumerate(items) if not it['dashed'] if it['cells'] == k_c]
            dashed_k_vals = {
                c[2] for i, it in enumerate(items) if it['dashed']
                for c in item_cands[i] if c[3] == k_c
            }
            dashed_k_cap = sum(
                1 for i, it in enumerate(items) if it['dashed']
                and any(c[3] == k_c for c in item_cands[i])
            )
            dark_k_vals = {v for rr, ct, v in self.by_cells.get(k_c, [])
                 if rr in dark_allowed_rars
                 if ct not in dark_excluded_cats_early}
            dark_k_cap = max(0, int(board['unknown_cells'] // max(1, k_c))) if dark_k_vals else 0
            if k_c >= 4 and dark_k_vals:
                dark_k_cap = min(dark_k_cap, max(2, int(board['unknown_cells'] // k_c)))
            valid_k, pruned_k = _subset_sum_filter_avg(avg_f, has_dec, [[c[2] for c in item_cands[i]] for i in solid_k], dashed_k_vals | dark_k_vals, dashed_k_cap + dark_k_cap)
            if len(valid_k) == 1:
                exact_size_totals[k_c] = valid_k[0]
                n_k, t_k = valid_k[0]
                if pruned_k:
                    for ipos, i_it in enumerate(solid_k):
                        filt = [c for c in item_cands[i_it] if c[2] in pruned_k[ipos]]
                        if filt:
                            item_cands[i_it] = filt
                clue_impacts.append(f'{k_c}格均价 {avg_f:g} → 反推精确 {n_k} 件 / 总值 {t_k / 10000:.2f}万')
        min_by_cat = self._min_by_cat
        min_by_rar = self._min_by_rar
        min_by_size = self._min_by_size
        for _pass in range(2):
            cur_los = {}
            cur_his = {}
            for i, cs in item_cands.items():
                if cs:
                    lo_i = hi_i = cs[0][2]
                    for c in cs:
                        v = c[2]
                        if v < lo_i:
                            lo_i = v
                        elif v > hi_i:
                            hi_i = v
                    cur_los[i] = lo_i
                    cur_his[i] = hi_i
                else:
                    cur_los[i] = 0
                    cur_his[i] = 0
            for cat, tot_v in eff_cat_total.items():
                def_idxs = [i for i, it in enumerate(items) if it.get('category') == cat]
                if not def_idxs:
                    continue
                n_known_exact = exact_cat_counts.get(cat)
                all_cat_on_def = cat in facts['full_cats'] | facts['known_rc_cats'] or n_known_exact is not None and n_known_exact == len(def_idxs)
                if all_cat_on_def and len(def_idxs) <= 14:
                    _, pr_c = _subset_sum_filter_avg(tot_v / len(def_idxs), True, [[c[2] for c in item_cands[i]] for i in def_idxs], set(), 0)
                    if pr_c:
                        for idx_p, i_it in enumerate(def_idxs):
                            filt = [c for c in item_cands[i_it] if c[2] in pr_c[idx_p]]
                            if filt and len(filt) < len(item_cands[i_it]):
                                item_cands[i_it] = filt
                                cur_los[i_it] = min((c[2] for c in filt))
                                cur_his[i_it] = max((c[2] for c in filt))
                rem_min = max(0, (n_known_exact or len(def_idxs)) - len(def_idxs)) * min_by_cat[cat]
                sum_lo = sum((cur_los[j] for j in def_idxs))
                sum_hi = sum((cur_his[j] for j in def_idxs))
                for i in def_idxs:
                    if items[i].get('exact_value') is not None or not item_cands[i]:
                        continue
                    hi_b = tot_v - (sum_lo - cur_los[i]) - rem_min
                    lo_b = tot_v - (sum_hi - cur_his[i]) if all_cat_on_def else 0
                    filt = [c for c in item_cands[i] if lo_b <= c[2] <= hi_b]
                    if filt and len(filt) < len(item_cands[i]):
                        item_cands[i] = filt
                        cur_los[i] = min((c[2] for c in filt))
                        cur_his[i] = max((c[2] for c in filt))
            for rr, tot_v in eff_rarity_total.items():
                def_idxs = [i for i, it in enumerate(items) if it['rarity'] == rr]
                if not def_idxs:
                    continue
                n_r_clue = facts['rarity_count'].get(rr)
                all_rr_on_def = agent_mode == 'miyabi' and (rr == 'C' and eff_round >= 1 or rr == 'B' and eff_round >= 2 or rr == 'A' and eff_round >= 3) or n_r_clue is not None and len(def_idxs) >= n_r_clue
                rem_min = max(0, (n_r_clue or len(def_idxs)) - len(def_idxs)) * min_by_rar[rr]
                sum_lo = sum((cur_los[j] for j in def_idxs))
                sum_hi = sum((cur_his[j] for j in def_idxs))
                for i in def_idxs:
                    if items[i].get('exact_value') is not None or not item_cands[i]:
                        continue
                    hi_b = tot_v - (sum_lo - cur_los[i]) - rem_min
                    lo_b = tot_v - (sum_hi - cur_his[i]) if all_rr_on_def else 0
                    filt = [c for c in item_cands[i] if lo_b <= c[2] <= hi_b]
                    if filt and len(filt) < len(item_cands[i]):
                        item_cands[i] = filt
                        cur_los[i] = min((c[2] for c in filt))
                        cur_his[i] = max((c[2] for c in filt))
            for k_c, (n_k, tot_k) in exact_size_totals.items():
                def_idxs = [i for i, it in enumerate(items) if not it['dashed'] if it['cells'] == k_c]
                if not def_idxs:
                    continue
                rem_n = max(0, n_k - len(def_idxs))
                rem_min = rem_n * min_by_size.get(k_c, 300)
                sum_lo = sum((cur_los[j] for j in def_idxs))
                sum_hi = sum((cur_his[j] for j in def_idxs))
                for i in def_idxs:
                    if items[i].get('exact_value') is not None or not item_cands[i]:
                        continue
                    hi_b = tot_k - (sum_lo - cur_los[i]) - rem_min
                    lo_b = tot_k - (sum_hi - cur_his[i]) if rem_n == 0 else 0
                    filt = [c for c in item_cands[i] if lo_b <= c[2] <= hi_b]
                    if filt and len(filt) < len(item_cands[i]):
                        item_cands[i] = filt
                        cur_los[i] = min((c[2] for c in filt))
                        cur_his[i] = max((c[2] for c in filt))
        custom_u_z_prob = None
        if allowed_u <= {'Z', 'S'} and u_indices and facts['rarity_count'].get('Z') is not None and facts['rarity_count'].get('S') is not None:
            rem_z_u = max(0, facts['rarity_count']['Z'] - colored_counts['Z'])
            rem_s_u = max(0, facts['rarity_count']['S'] - colored_counts['S'])
            if rem_z_u + rem_s_u > 0:
                custom_u_z_prob = rem_z_u / float(rem_z_u + rem_s_u)
        item_evs = {}
        item_los = {}
        item_his = {}
        item_extra = {}
        item_vars = {}
        item_z_prob = {}
        dashed_extra = 0.0
        implicit_exact_idxs = set()
        implicit_exact_sum = 0
        narrowed_sz_cnt = 0
        for idx, it in enumerate(items):
            m, lo, hi, extra, var, zp = self.eval_candidates_full(it, item_cands[idx], rule=rule, custom_u_z_prob=custom_u_z_prob)
            if it['rarity'] in facts['rarity_avg_info'] and it.get('exact_value') is None and lo != hi:
                m = float(facts['rarity_avg_info'][it['rarity']][0])
                var *= 0.25
            item_evs[idx] = m
            item_los[idx] = lo
            item_his[idx] = hi
            item_extra[idx] = extra
            item_vars[idx] = var
            item_z_prob[idx] = zp
            dashed_extra += extra
            if it.get('exact_value') is not None:
                continue
            if lo == hi and len(item_cands[idx]) > 0:
                implicit_exact_idxs.add(idx)
                implicit_exact_sum += lo
            elif it['rarity'] in ('Z', 'S', 'U') and len(set(c[2] for c in item_cands[idx])) < initial_cand_sizes[idx]:
                narrowed_sz_cnt += 1
        if exact_cnt > 0:
            notes.append(f'明牌×{exact_cnt}={exact_sum / 10000:.0f}万')
            clue_impacts.append(f'图鉴明牌识别 {exact_cnt} 件 → 精确锁定 {exact_sum / 10000:.1f}万')
        if implicit_exact_idxs:
            notes.append(f'隐式明牌×{len(implicit_exact_idxs)}={implicit_exact_sum / 10000:.0f}万')
            clue_impacts.append(f'跨约束唯一锁定隐式明牌 {len(implicit_exact_idxs)} 件 → 精确 {implicit_exact_sum / 10000:.1f}万')
        elif narrowed_sz_cnt > 0:
            clue_impacts.append(f'排他/上限约束缩窄 {narrowed_sz_cnt} 件高价值藏品候选区间')
        for rr, (avg_f, _) in facts['rarity_avg_info'].items():
            notes.append(f'{rr}均{avg_f / 10000:.1f}万')
            clue_impacts.append(f'所有{rr}级均价 {avg_f / 10000:.1f}万 → 已替换{rr}级估值')
        promoted_u = set()
        z_in_u_expected = 0.0
        if colored_counts['Z'] > 0 or (facts['rarity_count'].get('Z') or 0) > 0 or facts['max_rarity'] == 'Z':
            p_has_z = 1.0
        elif 'Z' not in allowed_u:
            p_has_z = 0.0
        else:
            p_has_z = rule.p_box_has_z
        joint_hidden_bonus = 0.0
        joint_hidden_cells = 0.0
        if facts['top_value_cells'] is not None:
            k_cells = facts['top_value_cells']
            other_floors = [item_los[i] for i, it in enumerate(items) if not it['dashed'] if it['cells'] != k_cells if i in item_los]
            other_evs = [item_evs[i] for i, it in enumerate(items) if not it['dashed'] if it['cells'] != k_cells if i in item_evs]
            single_floors = [v for v, _ in facts['single_values']]
            hard_floor = max(other_floors + single_floors + [0])
            soft_floor = max([hard_floor] + [int(e * 0.85) for e in other_evs])
            k_u = [i for i in u_solid_indices if items[i]['cells'] == k_cells if item_his[i] >= hard_floor]
            k_sz = [i for i, it in enumerate(items)
                 if not it['dashed']
                 if it['rarity'] in ('Z', 'S')
                 if it['cells'] == k_cells
                 if it.get('exact_value') is None
                 if i not in implicit_exact_idxs
                 if item_his[i] >= hard_floor]
            already_satisfied = any((not items[i]['dashed'] and items[i]['cells'] == k_cells and item_evs[i] >= max(soft_floor, 900000) for i in range(len(items))))
            if k_u:
                target_i = max(k_u, key=(lambda i: item_his[i]))
                old_m = item_evs[target_i]
                cs_hi = self.get_item_candidates(items[target_i], allowed_rarities=allowed_u & {'Z', 'S'} or allowed_u, excluded_cats=excl_u_solid, min_val_floor=max(hard_floor, soft_floor), max_val_ceil=item_his[target_i])
                m_hi, _, _, _, v_hi, zp_hi = self.eval_candidates_full(items[target_i], cs_hi, rule=rule)
                if m_hi > old_m:
                    item_evs[target_i] = m_hi
                    item_vars[target_i] = v_hi
                    item_los[target_i] = max(item_los[target_i], hard_floor)
                    if 'Z' in allowed_u:
                        item_z_prob[target_i] = max(item_z_prob[target_i], zp_hi if m_hi < 950000 else 0.65)
                    promoted_u.add(target_i)
                    notes.append(f'联合:{k_cells}格灰块≥{max(hard_floor, soft_floor) / 10000:.0f}万')
                    clue_impacts.append(f'联合推理: 最高价值为{k_cells}格 + 异格已知{max(hard_floor, soft_floor) / 10000:.0f}万 → {k_cells}格灰块提至 {m_hi / 10000:.0f}万')
            elif k_sz and not already_satisfied:
                target_i = max(k_sz, key=(lambda i: item_his[i]))
                old_m = item_evs[target_i]
                cs_hi = self.get_item_candidates(items[target_i], excluded_cats=excl_solid_colored, min_val_floor=max(hard_floor, soft_floor), max_val_ceil=item_his[target_i])
                m_hi, _, _, _, v_hi, _ = self.eval_candidates_full(items[target_i], cs_hi, rule=rule)
                if m_hi > old_m:
                    item_evs[target_i] = m_hi
                    item_vars[target_i] = v_hi
                    item_los[target_i] = max(item_los[target_i], hard_floor)
                    notes.append(f'联合:{k_cells}格藏品≥{max(hard_floor, soft_floor) / 10000:.0f}万')
                    clue_impacts.append(f'联合推理: 最高价值为{k_cells}格 ≥ 异格{max(hard_floor, soft_floor) / 10000:.0f}万 → 提权 +{(m_hi - old_m) / 10000:.0f}万')
            elif not already_satisfied and board['unknown_cells'] >= k_cells:
                cands = [v for rr, _, v in self.by_cells.get(k_cells, []) if rr in ('Z', 'S') if v >= max(hard_floor, TOP_VALUE_SOFT_FLOOR)]
                if not cands:
                    cands = [v for rr, _, v in self.by_cells.get(k_cells, []) if rr in ('Z', 'S') if v >= max(hard_floor, 500000)]
                if cands:
                    joint_hidden_bonus = self._weighted_val(cands, rule.get_value_power('S'))
                    joint_hidden_cells = float(k_cells)
                    notes.append(f'联合:暗格含{k_cells}格顶品')
                    clue_impacts.append(f'联合推理: 暗格必含{k_cells}格最高价值品(≥{hard_floor / 10000:.0f}万) → 锁定 {joint_hidden_bonus / 10000:.0f}万')
        rar_outline_used = 0
        dark_z_from_trc = 0.0
        dark_z_cells_from_trc = 0.0
        if facts['top_rarity_cells'] is not None:
            k_cells = facts['top_rarity_cells']
            has_colored_z_k = any((it['rarity'] == 'Z' and (it['cells'] == k_cells if not it['dashed'] else any((c[3] == k_cells for c in item_cands[i]))) for i, it in enumerate(items)))
            k_u = [i for i in u_solid_indices if items[i]['cells'] == k_cells if i not in promoted_u]
            k_u_z = [i for i in k_u if any((rr == 'Z' for rr, _, _, _ in item_cands[i]))] if 'Z' in allowed_u and p_has_z > 0 else []
            if not has_colored_z_k:
                if k_u_z:
                    target_i = max(k_u_z, key=(lambda i: item_his[i]))
                    it_u = items[target_i]
                    old_m = item_evs[target_i]
                    m_z, _, _, _ = self.item_stats(it_u, allowed_rarities={'Z'}, rule=rule, excluded_cats=excl_u_solid)
                    m_s, _, _, _ = self.item_stats(it_u, allowed_rarities={'S'}, rule=rule, excluded_cats=excl_u_solid)
                    w_z = min(0.9, p_has_z + (0.08 if facts['high_rar_outline'] > 0 and colored_counts['Z'] == 0 else 0.0))
                    new_m = w_z * m_z + (1.0 - w_z) * m_s
                    item_z_prob[target_i] = w_z
                    if new_m > old_m:
                        item_evs[target_i] = new_m
                        promoted_u.add(target_i)
                        rar_outline_used += 1
                        notes.append(f'联合:{k_cells}格最高品灰块')
                        clue_impacts.append(f'联合推理: 最高品质占{k_cells}格命中灰轮廓({it_u['w']}×{it_u['h']}) → 估值 {old_m / 10000:.0f}万→{new_m / 10000:.0f}万')
                elif k_u and p_has_z == 0.0:
                    target_i = max(k_u, key=(lambda i: item_his[i]))
                    it_u = items[target_i]
                    old_m = item_evs[target_i]
                    new_m, _, _, _ = self.item_stats(it_u, allowed_rarities={'S'}, rule=rule, excluded_cats=excl_u_solid)
                    if new_m > old_m:
                        item_evs[target_i] = new_m
                        promoted_u.add(target_i)
                        rar_outline_used += 1
                        notes.append(f'联合:{k_cells}格最高品灰块')
                        clue_impacts.append(f'联合推理: 最高品质(S)占{k_cells}格命中灰轮廓({it_u['w']}×{it_u['h']}) → 估值 {old_m / 10000:.0f}万→{new_m / 10000:.0f}万')
                elif p_has_z > 0.0:
                    k_u_dash_z = [i for i in u_indices
                         if items[i]['dashed']
                         if i not in promoted_u
                         if any((c[0] == 'Z' and c[3] == k_cells for c in item_cands[i]))] if 'Z' in allowed_u else []
                    if k_u_dash_z:
                        target_i = max(k_u_dash_z, key=(lambda i: max((c[2] for c in item_cands[i] if c[0] == 'Z' if c[3] == k_cells))))
                        it_u = items[target_i]
                        old_m = item_evs[target_i]
                        cs_zk = [c for c in item_cands[target_i] if c[0] == 'Z' if c[3] == k_cells]
                        m_zk, _, _, _, v_zk, _ = self.eval_candidates_full(it_u, cs_zk, rule=rule)
                        w_z = min(0.9, p_has_z + (0.06 if colored_counts['Z'] == 0 else 0.0))
                        new_m = w_z * m_zk + (1.0 - w_z) * old_m
                        if new_m > old_m:
                            old_ext = item_extra.get(target_i, 0.0)
                            new_ext = w_z * float(max(0, k_cells - 1)) + (1.0 - w_z) * old_ext
                            item_extra[target_i] = new_ext
                            dashed_extra += new_ext - old_ext
                            item_evs[target_i] = new_m
                            item_vars[target_i] = w_z * v_zk + (1.0 - w_z) * item_vars[target_i]
                            item_z_prob[target_i] = w_z
                            promoted_u.add(target_i)
                            rar_outline_used += 1
                            notes.append(f'联合:{k_cells}格最高品虚线灰块')
                            clue_impacts.append(f'联合推理: 最高品质占{k_cells}格命中虚线灰块({it_u.get('category') or 'U'}) → 估值 {old_m / 10000:.0f}万→{new_m / 10000:.0f}万')
                    elif facts['max_rarity'] == 'Z' and colored_counts['Z'] == 0:
                        if not facts['top_rar_values'] and facts['rarity_count'].get('Z') is None:
                            if 'Z' not in facts['rar_outlines_shown']:
                                if facts['rarity_cells'].get('Z') is None:
                                    if board['unknown_cells'] >= k_cells and joint_hidden_bonus == 0.0:
                                        pool_zk = [it_c['value'] for it_c in self.all_items
                                             if it_c['rarity'] == 'Z'
                                             if it_c['cells'] == k_cells
                                             if it_c['type'] not in excl_dashed]
                                        if pool_zk:
                                            m_zk = self._weighted_val(pool_zk, rule.get_value_power('Z'))
                                            joint_hidden_bonus += m_zk
                                            joint_hidden_cells += float(k_cells)
                                            dark_z_from_trc = 1.0
                                            dark_z_cells_from_trc = float(k_cells)
                                            notes.append(f'联合:暗格必含{k_cells}格Z')
                                            clue_impacts.append(f'联合推理: 最高品质为Z且占{k_cells}格(未显) → +{m_zk / 10000:.0f}万')
        if facts['high_val_outline'] > 0 and u_solid_indices:
            cand_u = [i for i in u_solid_indices if i not in promoted_u]
            if cand_u:
                target_i = max(cand_u, key=(lambda i: (item_his[i], items[i]['cells'])))
                other_max_lo = max([item_los[i] for i in range(len(items)) if i != target_i if i in item_los] + [v for v, _ in facts['single_values']] + [0])
                if item_his[target_i] >= other_max_lo:
                    old_m = item_evs[target_i]
                    floor_v = max(other_max_lo, TOP_VALUE_SOFT_FLOOR if eff_tier == 'vip' else 0)
                    cs_hi = self.get_item_candidates(items[target_i], allowed_rarities=allowed_u & {'Z', 'S'} or allowed_u, excluded_cats=excl_u_solid, min_val_floor=floor_v)
                    if not cs_hi:
                        cs_hi = self.get_item_candidates(items[target_i], allowed_rarities=allowed_u & {'Z', 'S'} or allowed_u, excluded_cats=excl_u_solid, min_val_floor=other_max_lo)
                    m_hi, _, _, _, _, zp_hi = self.eval_candidates_full(items[target_i], cs_hi, rule=rule)
                    has_big_colored = any((not items[i]['dashed'] and items[i]['rarity'] in ('Z', 'S') and item_evs[i] >= 1000000 for i in range(len(items))))
                    base_phit = 0.85 if len(u_solid_indices) == 1 else 0.7 if len(u_solid_indices) == 2 else 0.55
                    p_hit = base_phit * (0.55 if has_big_colored else 1.0)
                    new_m = p_hit * m_hi + (1.0 - p_hit) * old_m
                    if new_m > old_m + 30000:
                        item_evs[target_i] = new_m
                        item_z_prob[target_i] = p_hit * zp_hi + (1.0 - p_hit) * item_z_prob[target_i]
                        promoted_u.add(target_i)
                        it_u = items[target_i]
                        notes.append(f'最高价值灰块({it_u['w']}×{it_u['h']})')
                        clue_impacts.append(f'最高价值轮廓({it_u['w']}×{it_u['h']}) ≥ 场上保底{other_max_lo / 10000:.0f}万 → 估值 {old_m / 10000:.0f}万→{new_m / 10000:.0f}万')
        if facts['top_val_qual']:
            tv_pool = [i for i, it in enumerate(items)
                       if it['rarity'] in ('Z', 'S')
                       and (not facts['top_val_qual_solid'] or not it['dashed'])
                       and (not facts['top_val_qual_cat'] or it.get('category') is not None)]
            if tv_pool:
                other_max_lo_tv = max([item_los[i] for i in range(len(items)) if i in item_los] + [v for v, _ in facts['single_values']] + [TOP_VALUE_SOFT_FLOOR if eff_tier == 'vip' else 0])
                already_hi = any((item_evs[i] >= other_max_lo_tv for i in tv_pool))
                if not already_hi:
                    cand_tv = [i for i in tv_pool
                         if items[i].get('exact_value') is None
                         if i not in implicit_exact_idxs
                         if item_his[i] >= other_max_lo_tv]
                    if cand_tv:
                        t_i = max(cand_tv, key=(lambda i: (item_his[i], items[i]['cells'])))
                        old_m = item_evs[t_i]
                        excl_tv = excl_dashed if items[t_i]['dashed'] else excl_solid_colored
                        cs_tv = self.get_item_candidates(items[t_i], excluded_cats=excl_tv, min_val_floor=other_max_lo_tv)
                        if cs_tv:
                            m_tv = self.eval_candidates_full(items[t_i], cs_tv, rule=rule)[0]
                            p_tv = 0.88 if len(cand_tv) == 1 else 0.68 if len(cand_tv) == 2 else 0.52
                            new_m = p_tv * m_tv + (1.0 - p_tv) * old_m
                            if new_m > old_m + 25000:
                                item_evs[t_i] = new_m
                                notes.append(f'最高价有色提权+{(new_m - old_m) / 10000:.0f}万')
                                clue_impacts.append(f'最高价值品质已揭 → 场上顶品({items[t_i]['rarity']} {items[t_i]['w']}×{items[t_i]['h']})提至 {new_m / 10000:.0f}万')
        _max_promos = (facts['high_rar_outline'] - rar_outline_used) if agent_cfg.promote_multi_high_rar_outlines else min(1, facts['high_rar_outline'] - rar_outline_used)
        for _ in range(max(0, _max_promos)):
            if not u_solid_indices:
                break
            cand_u = [i for i in u_solid_indices if i not in promoted_u]
            if not cand_u or (allowed_u <= {'Z', 'S'} and 'Z' not in allowed_u):
                break
            def _u_has_z(idx_u):
                return any((rr == 'Z' for rr, _, _, _ in item_cands[idx_u]))

            z_cand_u = [i for i in cand_u if _u_has_z(i)] if 'Z' in allowed_u and p_has_z > 0.4 else []
            pool_u = z_cand_u if z_cand_u else cand_u
            target_i = max(pool_u, key=(lambda i: (item_his[i], items[i]['cells'])))
            it_u = items[target_i]
            old_m = item_evs[target_i]
            m_z, _, _, _ = self.item_stats(it_u, allowed_rarities={'Z'}, rule=rule, excluded_cats=excl_u_solid)
            m_s, _, _, _ = self.item_stats(it_u, allowed_rarities={'S'}, rule=rule, excluded_cats=excl_u_solid)
            has_z_shape = _u_has_z(target_i)
            if has_z_shape and 'Z' in allowed_u:
                w_z = 1.0 if p_has_z >= 0.99 and colored_counts['Z'] == 0 else p_has_z * 0.88
            else:
                w_z = 0.0
            m_sz = w_z * m_z + (1.0 - w_z) * m_s
            p_hit = 0.96 if len(pool_u) == 1 and z_cand_u else 0.85 if len(pool_u) == 1 else 0.72 if len(pool_u) <= 3 else 0.62
            if colored_counts['Z'] > 0:
                if facts['rarity_count'].get('Z') is None or facts['rarity_count'].get('Z') == 1:
                    p_hit *= 0.55
            new_m = max(old_m, p_hit * m_sz + (1.0 - p_hit) * old_m)
            if new_m > old_m + 30000:
                item_evs[target_i] = new_m
                item_z_prob[target_i] = p_hit * w_z + (1.0 - p_hit) * item_z_prob[target_i]
                promoted_u.add(target_i)
                notes.append(f'最高品质灰块({it_u['w']}×{it_u['h']})')
                clue_impacts.append(f'最高品质轮廓({it_u['w']}×{it_u['h']}) → 提权至 Z/S ({new_m / 10000:.0f}万)')
            else:
                break
        z_in_u_expected = sum((item_z_prob[idx] for idx in u_indices)) + (0.6 if joint_hidden_bonus >= 950000 and dark_z_from_trc == 0.0 else 0.0)
        u_z_cells_est = sum(((1.0 + item_extra.get(idx, 0.0) if items[idx]['dashed'] else float(items[idx]['cells'])) * item_z_prob[idx] for idx in u_indices))
        u_sz_total = 0.0
        u_s_cells_est = 0.0
        u_sz_cells_est = 0.0
        u_s_val_est = 0.0
        for idx in u_indices:
            it_u = items[idx]
            u_cells_eff = 1.0 + item_extra.get(idx, 0.0) if it_u['dashed'] else float(it_u['cells'])
            zp = item_z_prob[idx]
            if allowed_u <= {'Z', 'S'} or idx in promoted_u:
                u_sz_total += 1.0
                u_sz_cells_est += u_cells_eff
                sp_u = 1.0 - zp
                u_s_cells_est += u_cells_eff * sp_u
                u_s_val_est += item_evs[idx] * sp_u
            else:
                r_in_c = {c[0] for c in item_cands[idx]}
                w_sz = sum((rule.rarity_prior.get(rr, 0.0) for rr in r_in_c & {'Z', 'S'}))
                w_all = sum((rule.rarity_prior.get(rr, 0.0) for rr in r_in_c)) or 1.0
                sp_u = rule.rarity_prior.get('S', 0.0) / w_all if 'S' in r_in_c else 0.0
                u_sz_cells_est += u_cells_eff * (w_sz / w_all)
                u_s_cells_est += u_cells_eff * sp_u
                u_s_val_est += item_evs[idx] * sp_u
        if u_indices:
            u_sum = sum((item_evs[i] for i in u_indices))
            eff_u_set = set(allowed_u) | ({'Z', 'S'} if promoted_u else set())
            if 'Z' not in allowed_u:
                eff_u_set.discard('Z')
            tag = '/'.join(sorted(eff_u_set, key=(lambda x: -RARITY_ORDER[x])))
            notes.append(f'灰块×{len(u_indices)}({tag})={u_sum / 10000:.0f}万')
        size_residual_bonus = 0.0
        size_residual_cells = 0.0
        for k_c, (avg_f, _) in facts['size_avg_info'].items():
            cands_k = [v for _, _, v in self.by_cells.get(k_c, [])]
            if not cands_k or avg_f < min(cands_k) or avg_f > max(cands_k):
                continue
            k_idxs = [i for i, it in enumerate(items) if not it['dashed'] if it['cells'] == k_c]
            if k_c in exact_size_totals:
                n_k, tot_k = exact_size_totals[k_c]
                if len(k_idxs) == n_k and k_idxs:
                    old_k_sum = sum((item_evs[i] for i in k_idxs))
                    locked_k = [i for i in k_idxs if items[i].get('exact_value') is not None or i in implicit_exact_idxs]
                    free_k = [i for i in k_idxs if i not in locked_k]
                    rem_v = max(0.0, float(tot_k) - sum((item_evs[i] for i in locked_k)))
                    if free_k:
                        cur_free = sum((item_evs[i] for i in free_k))
                        for i in free_k:
                            item_evs[i] = item_evs[i] * rem_v / cur_free if cur_free > 0 else rem_v / len(free_k)
                            item_vars[i] *= 0.25
                    notes.append(f'{k_c}格精确={tot_k / 10000:.1f}万')
                    if abs(tot_k - old_k_sum) >= 20000:
                        clue_impacts.append(f'{k_c}格共{n_k}件总值精确替换 → {(tot_k - old_k_sum) / 10000:+.1f}万')
                elif n_k > len(k_idxs) and k_idxs:
                    rem_n = n_k - len(k_idxs)
                    rem_target = max(0.0, float(tot_k) - sum((item_evs[i] for i in k_idxs)))
                    dashed_k = [i for i, it in enumerate(items)
                         if it['dashed']
                         if any((c[3] == k_c for c in item_cands[i]))]
                    notes.append(f'{k_c}格精确={tot_k / 10000:.1f}万')
                    if not dashed_k and board['unknown_cells'] >= rem_n * k_c and 'S' not in eff_rarity_total and facts['rarity_count'].get('S') is None:
                        size_residual_bonus += rem_target
                        size_residual_cells += float(rem_n * k_c)
                continue
            if not k_idxs:
                continue
            sum_k_floor = sum((item_los[i] for i in k_idxs))
            est_max_k_count = len(k_idxs) + max(0, int(board['unknown_cells'] // max(1, k_c)))
            if avg_f * max(len(k_idxs), min(est_max_k_count, len(k_idxs) + 3)) < sum_k_floor * 0.9:
                continue
            old_k_sum = sum((item_evs[i] for i in k_idxs))
            locked_k = [i for i in k_idxs if items[i].get('exact_value') is not None or i in implicit_exact_idxs]
            non_exact_k = [i for i in k_idxs if i not in locked_k]
            rem_sum = avg_f * len(k_idxs) - sum((item_evs[i] for i in locked_k))
            if not non_exact_k:
                continue
            if not rem_sum >= 0:
                continue
            cur_ne = sum((item_evs[i] for i in non_exact_k))
            for i in non_exact_k:
                if i not in promoted_u:
                    item_evs[i] = item_evs[i] * rem_sum / cur_ne if cur_ne > 0 else rem_sum / len(non_exact_k)
                    item_vars[i] *= 0.35
            new_k_sum = sum((item_evs[i] for i in k_idxs))
            if not abs(new_k_sum - old_k_sum) >= 30000:
                continue
            notes.append(f'{k_c}格均{avg_f / 10000:.1f}万')
            clue_impacts.append(f'{k_c}格藏品均价 {avg_f / 10000:.1f}万 → 校准 {(new_k_sum - old_k_sum) / 10000:+.0f}万')
        handled_rar_totals = set()
        for rr, tot_val in eff_rarity_total.items():
            rr_idxs = [i for i, it in enumerate(items) if it['rarity'] == rr]
            all_rr_shown = agent_mode == 'miyabi' and (rr == 'C' and eff_round >= 1 or rr == 'B' and eff_round >= 2 or rr == 'A' and eff_round >= 3) or facts['rarity_count'].get(rr) is not None and len(rr_idxs) >= facts['rarity_count'][rr]
            if not all_rr_shown:
                continue
            if not rr_idxs:
                continue
            handled_rar_totals.add(rr)
            cur_rr_sum = sum((item_evs[i] for i in rr_idxs))
            diff_rr = tot_val - cur_rr_sum
            locked_rr = [i for i in rr_idxs if items[i].get('exact_value') is not None or i in implicit_exact_idxs]
            free_rr = [i for i in rr_idxs if i not in locked_rr]
            rem_tot = max(0.0, float(tot_val) - sum((item_evs[i] for i in locked_rr)))
            if free_rr:
                cur_free = sum((item_evs[i] for i in free_rr))
                for i in free_rr:
                    item_evs[i] = item_evs[i] * rem_tot / cur_free if cur_free > 0 else rem_tot / len(free_rr)
                    item_vars[i] = 0.0
            if not abs(diff_rr) >= 15000:
                continue
            clue_impacts.append(f'所有{rr}级总价值 {tot_val / 10000:.1f}万 → 精确修正 {diff_rr / 10000:+.1f}万')
            continue
        ev_rev = sum(item_evs.values())
        min_rev = sum(item_los.values())
        if state.get('est_low') and state['est_low'] > 0:
            raw_los_game = {}
            raw_min_game = 0
            for idx_g, it_g in enumerate(items):
                cs_g = self.get_item_candidates(it_g, allowed_rarities=None, excluded_cats=None)
                lo_g = min((c[2] for c in cs_g)) if cs_g else 0
                raw_los_game[idx_g] = lo_g
                raw_min_game += lo_g
            known_game_surp = 0
            dark_clue_floor = 0
            for cat_g, tot_cg in eff_cat_total.items():
                s_c = max(0, tot_cg - sum((raw_los_game[i] for i, it in enumerate(items) if it.get('category') == cat_g)))
                known_game_surp += s_c
                dark_clue_floor += s_c
            for cat_g, (avg_fg, _) in facts['cat_avg_info'].items():
                if cat_g not in eff_cat_total:
                    c_is = [i for i, it in enumerate(items) if it.get('category') == cat_g]
                    known_game_surp += max(0, int(round(avg_fg * max(1, len(c_is)))) - sum((raw_los_game[i] for i in c_is)))
            for rr_g, tot_rg in eff_rarity_total.items():
                s_r = max(0, tot_rg - sum((raw_los_game[i] for i, it in enumerate(items) if it['rarity'] == rr_g)))
                known_game_surp += s_r
                if rr_g not in handled_rar_totals:
                    dark_clue_floor += s_r
            for kc_g, (avg_fg, _) in facts['size_avg_info'].items():
                k_is = [i for i, it in enumerate(items) if not it['dashed'] if it['cells'] == kc_g]
                n_kg = exact_size_totals[kc_g][0] if kc_g in exact_size_totals else len(k_is)
                tot_kg = exact_size_totals[kc_g][1] if kc_g in exact_size_totals else int(round(avg_fg * max(1, n_kg)))
                s_k = max(0, tot_kg - sum((raw_los_game[i] for i in k_is)))
                known_game_surp += s_k
                if n_kg > len(k_is):
                    dark_clue_floor += max(0, int(round(avg_fg * (n_kg - len(k_is)))))
            for rr_g, cnt_rg in facts['rarity_count'].items():
                if rr_g in eff_rarity_total:
                    continue
                shown_rg = sum((1 for it in items if it['rarity'] == rr_g))
                if not cnt_rg > shown_rg:
                    continue
                if self.by_r.get(rr_g):
                    s_rc = (cnt_rg - shown_rg) * min((v for _, v in self.by_r[rr_g]))
                    known_game_surp += s_rc
                    dark_clue_floor += s_rc
            if facts['max_rarity'] == 'Z' and colored_counts['Z'] == 0 and 'Z' not in facts['rarity_count'] and 'Z' not in eff_rarity_total:
                z_min = min((v for _, v in self.by_r['Z']))
                known_game_surp += z_min
                dark_clue_floor += z_min
            for sv_g, _ in facts['single_values']:
                known_game_surp += sv_g
                dark_clue_floor += sv_g
            rev_only_est_low = max(0.0, float(state['est_low']) - float(dark_clue_floor))
            if rev_only_est_low > ev_rev:
                delta_lift = rev_only_est_low - ev_rev
                ev_rev = rev_only_est_low
                if delta_lift >= 50000:
                    clue_impacts.append(f'系统保底区间校准 → +{delta_lift / 10000:.0f}万')
            else:
                unexplained_gap = float(state['est_low']) - float(raw_min_game + known_game_surp)
                if unexplained_gap >= 45000:
                    add_hidden = unexplained_gap * 0.65
                    ev_rev += add_hidden
                    notes.append(f'保底隐含+{add_hidden / 10000:.0f}万')
                    clue_impacts.append(f'系统保底隐含未录线索增量 → +{add_hidden / 10000:.0f}万')
        if state.get('est_high') and state['est_high'] > 0 and facts['z_count'] is None and facts['s_count'] is None:
            ev_rev = min(ev_rev, float(state['est_high']))
        occ = [[False] * 12 for _ in range(10)]
        max_rev_r = -1
        for it in items:
            for rr in range(it['r'], min(10, it['r'] + it['h'])):
                for cc in range(it['c'], min(12, it['c'] + it['w'])):
                    occ[rr][cc] = True
                max_rev_r = max(max_rev_r, rr)
        packed_unk = 0
        tail_unk = 0
        for rr in range(10):
            for cc in range(12):
                if occ[rr][cc]:
                    continue
                has_below = any((occ[r2][cc] for r2 in range(rr + 1, 10)))
                has_right = any((occ[rr][c2] for c2 in range(cc + 1, 12)))
                if rr < max_rev_r or has_below or has_right:
                    packed_unk += 1
                else:
                    tail_unk += 1
        base_cell_ev = self.get_cell_ev(eff_tier)
        if agent_mode != 'miyabi' and agent_cfg.occupied_cell_rate_scale:
            occ_cap_ref = vp.miyabi_r2_exp_occ_cap_mid if eff_tier == 'mid' else 102.0
            base_cell_ev *= 120.0 / max(80.0, occ_cap_ref)
        if agent_mode == 'nangong_yu' and agent_cfg.nangong_exclude_dark_precious:
            factor = self._remaining_category_rate(
                dark_allowed_rars,
                NANGONG_PRECIOUS_CATS,
                rule,
                floor=agent_cfg.nangong_dark_rate_floor,
            )
            base_cell_ev *= factor
            clue_impacts.append(f'南宫羽排除珠宝/收藏暗格 → 暗格每格估值 ×{factor:.2f}')
        if facts['all_outlines_shown'] or (facts['total_item_count'] is not None and len(items) >= facts['total_item_count']):
            eff_unk = 0.0
            notes.append('全品已显0暗格')
        elif agent_mode == 'miyabi' and eff_round >= 3:
            tail_w = 0.02 if packed_unk == 0 and board['revealed_cells'] >= 90 else 0.1
            eff_unk = max(0.0, packed_unk + tail_unk * tail_w - dashed_extra - joint_hidden_cells - size_residual_cells)
            zc_known = facts['rarity_count'].get('Z')
            known_z_est = colored_counts['Z'] + z_in_u_expected
            if zc_known is not None:
                rem_z_cells_cap = max(0.0, float(zc_known) - known_z_est) * 3.5
            elif 'Z' in facts['rar_outlines_shown']:
                rem_z_cells_cap = 0.0
            elif known_z_est >= 0.9:
                rem_z_cells_cap = 0.8
            else:
                rem_z_cells_cap = rule.p_box_has_z * 3.2
            if 'S' in facts['rar_outlines_shown']:
                if eff_unk > rem_z_cells_cap:
                    eff_unk = rem_z_cells_cap
                    notes.append('S全轮廓已显')
            elif facts['s_cells'] is not None:
                s_used_est = solid_cells_by_r['S'] + sum((1.0 + item_extra.get(i, 0.0) for i, it in enumerate(items) if it['rarity'] == 'S' if it['dashed'])) + u_s_cells_est
                rem_s_cells_cap = max(0.0, float(facts['s_cells']) - s_used_est)
                sz_space_cap = rem_s_cells_cap + rem_z_cells_cap
                if eff_unk > sz_space_cap + 0.5:
                    old_unk = eff_unk
                    eff_unk = max(0.0, sz_space_cap)
                    clue_impacts.append(f'S级共{facts['s_cells']}格空间守恒(已占{s_used_est:.0f}格) → 暗格从{old_unk:.0f}压至{eff_unk:.0f}格')
            base_cell_ev = rule.miyabi_r3_sz_cell_ev
            if miyabi_dark_rate is not None and eff_tier == 'mid' and not board.get('has_chat_sticker'):
                base_cell_ev = miyabi_dark_rate(packed_unk, base_cell_ev)
            known_sz_tot = colored_counts['Z'] + colored_counts['S'] + u_sz_total
            sz_mult = 1.0
            if zc_known is None and known_z_est >= 1.0:
                sz_mult *= 0.93 if eff_tier == 'mid' else 0.86
            if eff_tier == 'vip' and facts['rarity_count'].get('S') is None and known_sz_tot >= 9.5:
                sz_mult *= max(0.8, 1.0 - (known_sz_tot - 9.0) * 0.1)
            if (
                eff_tier == 'mid'
                and vp.miyabi_r3_sz_saturation_cells is not None
                and facts['s_cells'] is None
                and facts['rarity_count'].get('S') is None
            ):
                sz_on_board = solid_cells_by_r['S'] + solid_cells_by_r['Z'] + u_sz_cells_est
                if sz_on_board >= vp.miyabi_r3_sz_saturation_cells:
                    sat_m = max(
                        vp.miyabi_r3_sz_saturation_floor,
                        1.0 - (sz_on_board - vp.miyabi_r3_sz_saturation_cells) * vp.miyabi_r3_sz_saturation_slope,
                    )
                    sz_mult *= sat_m
            base_cell_ev *= max(min(0.74, vp.miyabi_r3_sz_saturation_floor), sz_mult)
            notes.append(f'雅R3+:S/Z暗格{eff_unk:.0f}格')
        elif agent_mode == 'miyabi' and eff_round == 2:
            tail_w_r2 = 0.05 if packed_unk == 0 and board['revealed_cells'] >= 90 else 0.15
            geom_unk = packed_unk + tail_unk * tail_w_r2 - dashed_extra - joint_hidden_cells - size_residual_cells
            bottom_empty_discount = sum((max(0, 12 - sum(occ[rr])) * 0.6 for rr in (9, 8)))
            raw_unk = board['unknown_cells'] - dashed_extra - bottom_empty_discount - joint_hidden_cells - size_residual_cells
            exp_occ_cap = vp.miyabi_r2_exp_occ_cap_mid if eff_tier == 'mid' else 102.0
            max_occ_unk = max(0.0, exp_occ_cap - board['revealed_cells'] - dashed_extra - joint_hidden_cells - size_residual_cells)
            eff_unk = max(0.0, max(geom_unk, min(raw_unk, max_occ_unk)))
            base_cell_ev = rule.miyabi_r2_asz_cell_ev
            if eff_unk > 0 and facts['s_cells'] is None and facts['rarity_count'].get('S') is None:
                sz_on_board = solid_cells_by_r['S'] + solid_cells_by_r['Z'] + u_sz_cells_est
                if sz_on_board >= 20.0:
                    sat_disc = max(0.62, 1.0 - (sz_on_board - 18.0) * 0.022)
                    base_cell_ev *= sat_disc
            notes.append(f'雅R2:A/S/Z暗格{eff_unk:.0f}格')
        elif agent_mode == 'remiel' and eff_round >= 4 and items:
            eff_unk = 0.0
            notes.append('蕾米埃尔R4:全场品质已全显')
        else:
            geom_unk = packed_unk - dashed_extra - joint_hidden_cells - size_residual_cells
            bottom_empty_discount = sum((max(0, 12 - sum(occ[rr])) * 0.55 for rr in (9, 8)))
            raw_unk = board['unknown_cells'] - dashed_extra - bottom_empty_discount - joint_hidden_cells - size_residual_cells
            exp_occ_cap = vp.miyabi_r2_exp_occ_cap_mid if eff_tier == 'mid' else 102.0
            max_occ_unk = max(0.0, exp_occ_cap - board['revealed_cells'] - dashed_extra - joint_hidden_cells - size_residual_cells)
            eff_unk = max(0.0, max(geom_unk, min(raw_unk, max_occ_unk)))
            if agent_mode == 'miyabi' and eff_round == 1:
                base_cell_ev = base_cell_ev * 1.15
        if facts['total_item_count'] is not None and len(items) < facts['total_item_count']:
            rem_items = facts['total_item_count'] - len(items)
            eff_unk = min(eff_unk, float(rem_items) * 4.5)
        raw_eff_unk_for_ratio = eff_unk
        clue_bonus = joint_hidden_bonus + size_residual_bonus
        unk_scale = 1.0
        dark_value_grades = None
        if not (agent_mode == 'miyabi' and eff_round >= 2):
            for rr in ('B', 'C'):
                tot_c = facts['rarity_cells'].get(rr)
                if tot_c is not None:
                    extra_low = max(0, tot_c - cells_by_r[rr])
                    if extra_low > 0:
                        deduct = extra_low * 0.85
                        eff_unk = max(0.0, eff_unk - deduct)
                        notes.append(f'{rr}级{tot_c}格')
                        clue_impacts.append(f'所有{rr}级占{tot_c}格 → 未知格-{deduct:.0f} ({-deduct * base_cell_ev / 10000:+.0f}万)')
        if not (agent_mode == 'miyabi' and eff_round >= 3):
            tot_ac = facts['rarity_cells'].get('A')
            if tot_ac is not None and 'A' not in handled_rar_totals:
                a_known_c = solid_cells_by_r['A'] + sum((1.0 + item_extra.get(i, 0.0) for i, it in enumerate(items) if it['rarity'] == 'A' if it['dashed']))
                miss_ac = max(0.0, float(tot_ac) - a_known_c)
                if miss_ac >= 1.5:
                    clue_bonus += miss_ac * rule.a_cell_ev
                    eff_unk = max(0.0, eff_unk - miss_ac)
                    notes.append(f'A级{tot_ac}格')
                    clue_impacts.append(f'所有A级占{tot_ac}格(暗处{miss_ac:.0f}格) → 精确替换暗格估值')
        z_accounted = z_in_u_expected + dark_z_from_trc
        dark_z_cells_accounted = dark_z_cells_from_trc
        for val, is_big in facts['single_values']:
            z_val_cs = [it_c['cells'] for it_c in self.all_items if it_c['rarity'] == 'Z' if it_c['value'] == val]
            est_zc_val = sum(z_val_cs) / len(z_val_cs) if z_val_cs else float(facts['top_rarity_cells'] or (6.0 if is_big else 3.5))
            any_cand_has_val = any((any((c[2] == val for c in item_cands[i])) for i in range(len(items))))
            if not any_cand_has_val or (val >= 500000 and colored_counts['Z'] == 0 and colored_counts['S'] == 0 and not u_indices):
                is_z_single = val >= 800000 or val in facts['top_rar_values']
                deduct = est_zc_val if is_z_single else 6.0 if is_big else 3.0
                clue_bonus += val
                eff_unk = max(0.0, eff_unk - deduct)
                if is_z_single:
                    z_accounted += 1.0
                    dark_z_cells_accounted += est_zc_val
                notes.append(f'线索单品+{val / 10000:.0f}万')
                clue_impacts.append(f'单件藏品价值{val / 10000:.0f}万(不在明面) → +{(val - deduct * base_cell_ev) / 10000:.0f}万')
                continue
            if val in facts['top_rar_values']:
                any_zu_z_val = any((any((c[0] == 'Z' and c[2] == val for c in item_cands[i])) for i in range(len(items))
                     if items[i]['rarity'] in ('Z', 'U')))
                if not any_zu_z_val and facts['z_count'] != 0:
                    s_has_trc = True
                    if facts['top_rarity_cells'] is not None:
                        s_has_trc = any((it_c['rarity'] == 'S' and it_c['value'] == val and it_c['cells'] == facts['top_rarity_cells'] for it_c in self.all_items))
                    p_z_top = (1.0 if (colored_counts['Z'] > 0 or facts['max_rarity'] == 'Z' or (facts['z_count'] or 0) > 0 or not s_has_trc) else rule.p_box_has_z)
                    deduct = p_z_top * est_zc_val
                    s_match_evs = [item_evs[i] for i in range(len(items))
                         if items[i]['rarity'] == 'S'
                         if items[i].get('exact_value') is None
                         if any((c[2] == val for c in item_cands[i]))]
                    s_lift = max(0.0, float(val) - max(s_match_evs)) if s_match_evs else 0.0
                    add_v = p_z_top * float(val) + (1.0 - p_z_top) * s_lift
                    clue_bonus += add_v
                    eff_unk = max(0.0, eff_unk - deduct)
                    z_accounted += p_z_top
                    dark_z_cells_accounted += deduct
                    notes.append(f'顶品单价+{val / 10000:.0f}万')
                    clue_impacts.append(f'最高品质单件价值{val / 10000:.0f}万(暗处Z锁定) → +{(add_v - deduct * base_cell_ev) / 10000:.0f}万')
        if 'Z' in eff_rarity_total and 'Z' not in handled_rar_totals:
            z_board_sum = sum((item_evs[i] for i, it in enumerate(items) if it['rarity'] == 'Z')) + sum((item_evs[idx] * item_z_prob[idx] for idx in u_indices))
            rem_z_val = max(0.0, float(eff_rarity_total['Z']) - z_board_sum)
            clue_bonus += rem_z_val
            eff_unk = max(0.0, eff_unk - 4.0)
            z_accounted += 1.0
            handled_rar_totals.add('Z')
            notes.append(f'Z总{eff_rarity_total['Z'] / 10000:.0f}万')
            clue_impacts.append(f'所有Z级总价值 {eff_rarity_total['Z'] / 10000:.1f}万 → 暗处精确补 +{rem_z_val / 10000:.1f}万')
        zc = facts['rarity_count'].get('Z')
        if 'Z' not in eff_rarity_total:
            if zc is not None:
                if zc == 0:
                    notes.append('Z=0')
                    src_lbl = f'最高品质={facts['max_rarity']} → Z=0' if facts['max_rarity'] and facts['max_rarity'] != 'Z' else 'Z级数量=0'
                    if conditional_dark_value and eff_tier == 'mid' and agent_mode == 'miyabi' and eff_round >= 2:
                        # Condition the per-cell price separately from the geometry estimate.
                        # Exact grade totals are added as residual clues elsewhere.
                        dark_value_grades = (dark_allowed_rars & {'A', 'S'}) - eff_rarity_total.keys()
                    else:
                        factor = 0.78 if agent_mode == 'miyabi' and eff_round >= 3 else 0.72
                        delta = eff_unk * base_cell_ev * unk_scale * (factor - 1.0)
                        unk_scale *= factor
                        clue_impacts.append(f'{src_lbl} → 未知格×{factor:.2f} ({delta / 10000:+.0f}万)')
                else:
                    miss_z = max(0.0, zc - colored_counts['Z'] - z_accounted)
                    if miss_z >= 0.45 and (eff_unk >= 1.0 or board['unknown_cells'] >= 2):
                        z_vs = [v for _, v in self.by_r['Z']]
                        z_val = self._weighted_val(z_vs, rule.get_value_power('Z'))
                        deduct = miss_z * 4.0
                        clue_bonus += miss_z * z_val
                        eff_unk = max(0.0, eff_unk - deduct)
                        if vp.account_miss_z_for_conservation:
                            z_accounted += miss_z
                        notes.append(f'隐含Z×{miss_z:.1f}'.replace('.0', ''))
                        clue_impacts.append(f'Z级共{zc}件(未显{miss_z:.1f}件) → +{(miss_z * z_val - deduct * base_cell_ev) / 10000:.0f}万')
                        if eff_unk > 0:
                            unk_scale *= 0.85 if agent_mode == 'miyabi' and eff_round >= 3 else 0.75
                    elif eff_unk > 0:
                        unk_scale *= 0.68 if agent_mode == 'miyabi' and eff_round >= 3 else 0.75
            elif facts['rarity_cells'].get('Z') is not None and facts['rarity_cells']['Z'] > 0:
                z_known_c = solid_cells_by_r['Z'] + sum((1.0 + item_extra.get(i, 0.0) for i, it in enumerate(items) if it['rarity'] == 'Z' if it['dashed'])) + u_z_cells_est + dark_z_cells_accounted
                miss_zc = max(0.0, float(facts['rarity_cells']['Z']) - z_known_c)
                if miss_zc >= 1.0:
                    k_z = int(round(miss_zc))
                    max_dark_z = max(1, 2 - colored_counts['Z'] - int(round(z_accounted)))
                    z_sz_evs = {}
                    for csz in (1, 2, 4, 6, 12):
                        ceil_sz = None
                        if csz in exact_size_totals:
                            ceil_sz = exact_size_totals[csz][1]
                        elif csz in facts['size_avg']:
                            ceil_sz = facts['size_avg'][csz] * max(1, min(10, 108 // csz))
                        pool_z = [it_c['value'] for it_c in self.all_items
                             if it_c['rarity'] == 'Z'
                             if it_c['cells'] == csz
                             if it_c['type'] not in dark_excluded_cats_early
                             if ceil_sz is None or it_c['value'] <= ceil_sz]
                        if pool_z:
                            z_sz_evs[csz] = self._weighted_val(pool_z, rule.get_value_power('Z'))
                    parts = []
                    if k_z in z_sz_evs:
                        parts.append(([k_z], 0.55, z_sz_evs[k_z]))
                    if max_dark_z >= 2:
                        for a_z in (1, 2, 4, 6, 12):
                            b_z = k_z - a_z
                            if a_z <= b_z:
                                if a_z in z_sz_evs:
                                    if b_z in z_sz_evs:
                                        parts.append(([a_z, b_z], 0.45, z_sz_evs[a_z] + z_sz_evs[b_z]))
                    trc_z = facts['top_rarity_cells']
                    if trc_z is not None:
                        if not any((it['rarity'] == 'Z' and it['cells'] == trc_z for it in items)):
                            filt_parts = [p for p in parts if trc_z in p[0]]
                            if filt_parts:
                                parts = filt_parts
                    if parts:
                        sw_p = sum((p[1] for p in parts))
                        z_add_ev = sum((p[1] * p[2] for p in parts)) / sw_p
                    else:
                        z_add_ev = min(miss_zc, 8.0) * 230000.0
                    clue_bonus += z_add_ev
                    eff_unk = max(0.0, eff_unk - miss_zc)
                    notes.append(f'Z级{facts['rarity_cells']['Z']}格')
                    clue_impacts.append(f'所有Z级共{facts['rarity_cells']['Z']}格(暗处{miss_zc:.0f}格) → +{z_add_ev / 10000:.0f}万')
                if eff_unk > 0:
                    unk_scale *= 0.85 if agent_mode == 'miyabi' and eff_round >= 3 else 0.74
            elif facts['max_rarity'] == 'Z' and colored_counts['Z'] == 0 and z_accounted < 0.45 and eff_unk >= 1.0:
                z_vs = [v for _, v in self.by_r['Z']]
                z_val = self._weighted_val(z_vs, rule.get_value_power('Z'))
                deduct = 4.0
                clue_bonus += z_val
                eff_unk = max(0.0, eff_unk - deduct)
                notes.append('必含Z')
                clue_impacts.append(f'最高品质为Z(未显) → +{(z_val - deduct * base_cell_ev) / 10000:.0f}万')
        u_s_in_rev = max(0.0, u_sz_total - min(u_sz_total, z_in_u_expected))
        s_cells_known = solid_cells_by_r['S'] + sum((1.0 + item_extra.get(i, 0.0) for i, it in enumerate(items) if it['rarity'] == 'S' if it['dashed'])) + u_s_cells_est
        if 'S' in eff_rarity_total and 'S' not in handled_rar_totals:
            s_board_sum = sum((item_evs[i] for i, it in enumerate(items) if it['rarity'] == 'S')) + u_s_val_est
            rem_s_val = max(0.0, float(eff_rarity_total['S']) - s_board_sum)
            clue_bonus += rem_s_val
            if agent_mode == 'miyabi' and eff_round >= 3:
                eff_unk = 0.0
            else:
                eff_unk = max(0.0, eff_unk - rem_s_val / max(1.0, rule.s_cell_ev))
                if vp.account_miss_z_for_conservation and eff_unk > 0:
                    unk_scale *= 0.60
            handled_rar_totals.add('S')
            notes.append(f'S总精确={eff_rarity_total['S'] / 10000:.0f}万')
            clue_impacts.append(f'所有S级总价值 {eff_rarity_total['S'] / 10000:.1f}万 → 暗处精确锁定 +{rem_s_val / 10000:.1f}万(0重算)')
        else:
            if facts['s_cells'] is not None and s_cells_known >= facts['s_cells']:
                delta = eff_unk * base_cell_ev * unk_scale * -0.5
                unk_scale *= 0.5
                notes.append(f'S已全显({facts['s_cells']}格)')
                clue_impacts.append(f'S级共{facts['s_cells']}格(已全显) → {delta / 10000:+.0f}万')
            sc = facts['rarity_count'].get('S')
            if sc is not None:
                miss_s = max(0.0, sc - colored_counts['S'] - u_s_in_rev)
                if miss_s >= 0.5:
                    if facts['rarity_avg'].get('S'):
                        s_val = float(facts['rarity_avg']['S'])
                    else:
                        avail_c_per_s = eff_unk / miss_s if eff_unk > 0 else 3.3
                        if avail_c_per_s <= 2.3:
                            s_pool = [it_c['value'] for it_c in self.all_items if it_c['rarity'] == 'S' if it_c['cells'] <= 2]
                        elif avail_c_per_s <= 2.9:
                            s_pool = [it_c['value'] for it_c in self.all_items if it_c['rarity'] == 'S' if it_c['cells'] <= 4]
                        else:
                            s_pool = [v for _, v in self.by_r['S']]
                        s_val = self._weighted_val(s_pool, rule.get_value_power('S'))
                        if 2 in exact_size_totals and avail_c_per_s <= 2.7:
                            n2, tot2 = exact_size_totals[2]
                            solid2 = [i for i, it in enumerate(items) if not it['dashed'] if it['cells'] == 2]
                            rem_n2 = max(0, n2 - len(solid2))
                            if rem_n2 >= 2:
                                rem_v2 = max(0.0, float(tot2) - sum((item_evs[i] for i in solid2)))
                                avg_rem2 = rem_v2 / rem_n2
                                w2 = min(0.75, rem_n2 / miss_s)
                                s_val = w2 * avg_rem2 + (1.0 - w2) * s_val
                    if facts['s_cells'] is not None:
                        rem_s_cells = max(0.0, float(facts['s_cells'] - s_cells_known))
                        deduct = max(miss_s * 2.5, rem_s_cells)
                        s_add_total = max(miss_s * s_val, rem_s_cells * rule.s_cell_ev) if (not facts['rarity_avg'].get('S') and rem_s_cells / miss_s >= 3.5) else miss_s * s_val
                    else:
                        deduct = miss_s * 3.2
                        s_add_total = miss_s * s_val
                    clue_bonus += s_add_total
                    eff_unk = max(0.0, eff_unk - deduct)
                    if agent_mode == 'miyabi' and eff_round == 2:
                        unk_scale *= 0.65
                    elif agent_mode != 'miyabi' and vp.account_miss_z_for_conservation and eff_unk > 0:
                        unk_scale *= 0.60
                    z_full = zc is not None and colored_counts['Z'] + z_accounted >= zc - 0.05 or colored_counts['Z'] >= 2
                    if agent_mode == 'miyabi' and eff_round >= 3 and z_full and eff_unk > 0:
                        clue_impacts.append(f'Z/S 均已全部计入 → 剩余 {eff_unk:.0f} 暗格视为空箱底')
                        eff_unk = 0.0
                    notes.append(f'隐含S×{miss_s:.0f}')
                    clue_impacts.append(f'S级共{sc}件(暗处{miss_s:.0f}件) → +{s_add_total / 10000:.0f}万(已扣暗格)')
                elif (zc is not None and colored_counts['Z'] >= zc) or colored_counts['Z'] >= 2:
                    delta = eff_unk * base_cell_ev * unk_scale * -0.75
                    unk_scale *= 0.25
                    notes.append('无剩余S/Z')
                    clue_impacts.append(f'S/Z均已全显 → {delta / 10000:+.0f}万')
            elif facts['s_cells'] is not None:
                if facts['s_cells'] > s_cells_known + 1.5:
                    miss_sc = float(facts['s_cells']) - s_cells_known
                    if agent_mode == 'miyabi' and eff_round >= 3:
                        dash_s_slacks = []
                        for i, it in enumerate(items):
                            if it['rarity'] == 'S' and it['dashed'] and item_cands[i]:
                                cur_c = 1.0 + item_extra.get(i, 0.0)
                                max_c = max((c[3] for c in item_cands[i]))
                                slk = max(0.0, float(max_c) - cur_c)
                                if slk > 0.1:
                                    lg_cs = [c for c in item_cands[i] if c[3] > cur_c]
                                    m_lg = self.eval_candidates_full(it, lg_cs, rule=rule)[0] if lg_cs else item_evs[i]
                                    dash_s_slacks.append((i, slk, m_lg))
                        tot_s_slk = sum((x[1] for x in dash_s_slacks))
                        if tot_s_slk >= 1.0:
                            free_dark_s = max(0.0, eff_unk - tot_s_slk)
                            forced_exp = max(0.0, miss_sc - free_dark_s)
                            est_exp = min(tot_s_slk, min(miss_sc, max(forced_exp, miss_sc * (tot_s_slk / (tot_s_slk + free_dark_s + 1e-6)))))
                            exp_frac = est_exp / tot_s_slk
                            delta_dash_ev = sum((exp_frac * (m_lg - item_evs[idx_s]) for idx_s, _, m_lg in dash_s_slacks))
                            ev_rev = max(min_rev, ev_rev + delta_dash_ev)
                            miss_sc = max(0.0, miss_sc - est_exp)
                            eff_unk = max(0.0, eff_unk - est_exp)
                            clue_impacts.append(f'虚线S块扩张消化 {est_exp:.1f} 格 → 修正已显估值 {delta_dash_ev / 10000:+.1f}万')
                    if miss_sc >= 1.0:
                        s_cell_ev = float(facts['rarity_avg']['S']) / 3.25 if facts['rarity_avg'].get('S') else rule.s_cell_ev
                        clue_bonus += miss_sc * s_cell_ev
                        eff_unk = max(0.0, eff_unk - miss_sc)
                        if agent_mode == 'miyabi' and eff_round == 2 and eff_unk > 0:
                            unk_scale *= 0.72
                        notes.append(f'隐含S格×{miss_sc:.0f}')
                        clue_impacts.append(f'S级共{facts['s_cells']}格(暗处{miss_sc:.0f}格) → +{miss_sc * s_cell_ev / 10000:.0f}万(已扣暗格)')
        if dark_value_grades is not None:
            # S count and occupancy clues above already account for the missing S.
            if facts['rarity_count'].get('S') is not None or facts['s_cells'] is not None:
                dark_value_grades.discard('S')
            cell_prices = {'A': rule.a_cell_ev, 'S': rule.s_cell_ev}
            grades = sorted(dark_value_grades)
            weight = sum(rule.rarity_prior[grade] for grade in grades)
            conditional_cell_ev = (
                sum(rule.rarity_prior[grade] * cell_prices[grade] for grade in grades) / weight
                if weight else 0.0
            )
            if eff_unk > 0:
                label = '/'.join(grades) if grades else '无未计入品质'
                clue_impacts.append(f'Z=0 → 剩余暗格按{label}计价，每格{conditional_cell_ev / 10000:.2f}万')
            base_cell_ev = conditional_cell_ev
        residual_cell_ev = base_cell_ev * unk_scale
        ev_unk = eff_unk * residual_cell_ev + clue_bonus
        prelim_unk_ratio = min(1.0, eff_unk / 120.0)
        if zc is None and prelim_unk_ratio >= 0.35 and colored_counts['Z'] >= 2 and not facts['known_r_cats']:
            z_unit = 650000.0 if eff_tier == 'vip' else 420000.0
            deplete = z_unit * prelim_unk_ratio
            ev_unk = max(0.0, ev_unk - deplete)
            notes.append(f'双Z已显-{deplete / 10000:.0f}万')
            clue_impacts.append(f'前期已显{colored_counts['Z']}件Z级(防暗格超额计Z) → -{deplete / 10000:.0f}万')
        dark_excluded_cats = set(facts['full_cats']) | set(facts['known_rc_cats']) | set(facts['known_ro_cats']) | set(facts['cat_outline_cats'])
        for cat, cat_tot in eff_cat_total.items():
            exp_cat = 0.0
            for i, it in enumerate(items):
                if it['rarity'] in 'ZSABC':
                    excl_c = excl_dashed if it['dashed'] else excl_solid_colored
                    p_c = self._cat_prob_for_colored(it, cat, excl_c)
                else:
                    excl_c = excl_dashed if it['dashed'] else excl_u_solid
                    if it.get('category') == cat:
                        p_c = 1.0
                    elif it.get('category') is not None or cat in excl_c:
                        p_c = 0.0
                    else:
                        p_c = 1.0 / max(1, 6 - len(excl_c))
                exp_cat += p_c * item_evs.get(i, 0.0)
            if cat not in dark_excluded_cats:
                exp_cat += ev_unk / max(1, 6 - len(dark_excluded_cats))
            diff_cat = (cat_tot - exp_cat) * 0.75
            if not abs(diff_cat) >= 50000:
                continue
            total_after_cat = max(0.0, ev_rev + ev_unk + diff_cat)
            ev_unk = max(0.0, total_after_cat - ev_rev) if ev_rev + ev_unk + diff_cat >= ev_rev else 0.0
            if ev_rev + ev_unk + diff_cat < ev_rev and diff_cat < 0:
                ev_rev = max(min_rev, total_after_cat)
            notes.append(f'{cat[:2]}总{cat_tot / 10000:.0f}万')
            clue_impacts.append(f'{cat}总价值 {cat_tot / 10000:.1f}万 → 校准 {diff_cat / 10000:+.0f}万')
            continue
        for cat, (avg_f, valid_c) in multi_cat_avg.items():
            exp_n_c = 0.0
            exp_cat = 0.0
            for i, it in enumerate(items):
                if it['rarity'] in 'ZSABC':
                    excl_c = excl_dashed if it['dashed'] else excl_solid_colored
                    p_c = self._cat_prob_for_colored(it, cat, excl_c)
                else:
                    excl_c = excl_dashed if it['dashed'] else excl_u_solid
                    if it.get('category') == cat:
                        p_c = 1.0
                    elif it.get('category') is not None or cat in excl_c:
                        p_c = 0.0
                    else:
                        p_c = 1.0 / max(1, 6 - len(excl_c))
                exp_n_c += p_c
                exp_cat += p_c * item_evs.get(i, 0.0)
            if cat not in dark_excluded_cats:
                rem_cat_slots = max(1, 6 - len(dark_excluded_cats))
                dark_n_est = eff_unk / 3.2 / rem_cat_slots
                if avg_f >= 650000:
                    dark_n_est = min(1.2, eff_unk / 9.0 / rem_cat_slots)
                exp_n_c += dark_n_est
                exp_cat += ev_unk / rem_cat_slots
            lo_n, hi_n = valid_c[0][0], valid_c[-1][0]
            clamped_n = max(float(lo_n), min(float(hi_n), exp_n_c))
            est_cat_tot = avg_f * clamped_n
            diff_cat = (est_cat_tot - exp_cat) * 0.65
            if not abs(diff_cat) >= 60000:
                continue
            ev_rev = max(min_rev, ev_rev + diff_cat)
            notes.append(f'{cat[:2]}均{avg_f / 10000:.1f}万')
            clue_impacts.append(f'{cat}均价 {avg_f / 10000:.1f}万(估{clamped_n:.1f}件) → 校准 {diff_cat / 10000:+.0f}万')
            continue
        ev_total = ev_rev + ev_unk
        cell_avg_active = facts['all_cell_avg'] is not None
        cell_avg_std = 0.0
        cell_avg_lo_occ = board['revealed_cells']
        if cell_avg_active:
            avg_f, has_dec = facts.get('all_cell_avg_info') or (float(facts['all_cell_avg']), False)
            min_dashed_extra = sum((max(0, min((w * h for w, h in it.get('feasible_shapes') or [(1, 1)])) - 1) for it in items
                 if it['dashed']))
            sum_known_rar_cells = sum((max(solid_cells_by_r[r], facts['rarity_cells'].get(r, 0)) for r in 'ZSABC'))
            min_board_occ = min(120, max(board['revealed_cells'] + min_dashed_extra, sum_known_rar_cells))
            abc_all_shown = all((r in facts['rar_outlines_shown'] for r in ('A', 'B', 'C')))
            if facts['all_outlines_shown'] or board['unknown_cells'] == 0 or (facts['total_item_count'] is not None and len(items) >= facts['total_item_count'] and dashed_extra == 0):
                est_occ = float(board['revealed_cells'])
                lo_occ = hi_occ = int(board['revealed_cells'])
                sigma_occ = 0.0
            elif (agent_mode == 'miyabi' and eff_round >= 3) or abc_all_shown:
                est_occ = min(120.0, max(float(min_board_occ), float(board['revealed_cells']) + packed_unk + 0.12 * tail_unk))
                lo_occ = max(min_board_occ, 88 if eff_tier == 'vip' else 78, int(board['revealed_cells'] + max(0.0, packed_unk - 5.0)))
                hi_occ = min(120, int(board['revealed_cells'] + board['unknown_cells']))
                sigma_occ = max(0.5, min(2.5, 0.25 * board['unknown_cells']))
            else:
                raw_occ_est = min(118.0, max(float(min_board_occ), float(board['revealed_cells']) + packed_unk * 0.9 + tail_unk * 0.28))
                prior_occ = 101.5 if eff_tier == 'vip' else 96.0
                w_b = min(1.0, (board['revealed_cells'] + packed_unk) / 80.0)
                est_occ = max(float(min_board_occ), w_b * raw_occ_est + (1.0 - w_b) * max(prior_occ, float(min_board_occ)))
                lo_occ = max(min_board_occ, 88 if eff_tier == 'vip' else 78)
                hi_occ = min(120, int(board['revealed_cells'] + board['unknown_cells']))
                sigma_occ = max(1.0, min(5.0, 0.2 * board['unknown_cells']))
            if lo_occ > hi_occ:
                lo_occ = hi_occ
            valid_occ = []
            for tol_c in (0.002, 0.011):
                for c_try in range(lo_occ, hi_occ + 1):
                    if c_try <= 0:
                        continue
                    tot50 = int(round(avg_f * c_try / 50.0)) * 50
                    if has_dec:
                        if not abs(round(tot50 / c_try, 2) - round(avg_f, 2)) <= tol_c:
                            continue
                        valid_occ.append((c_try, tot50))
                    else:
                        if not abs(tot50 / c_try - round(avg_f)) < 1e-6:
                            continue
                        valid_occ.append((c_try, tot50))
                if not valid_occ:
                    if has_dec:
                        continue
                break
            if len(valid_occ) == 1:
                locked_c, exact_tot = valid_occ[0]
                ev_total = float(exact_tot)
                cell_avg_std = 0.0
                cell_avg_lo_occ = locked_c
                facts['all_cell_avg_locked'] = True
                occ_tag = f'{locked_c}格精确锁死'
            elif len(valid_occ) >= 2:
                ws = [math.exp(-0.5 * ((c_i - est_occ) / max(1.0, sigma_occ)) ** 2) for c_i, _ in valid_occ]
                w_sum = sum(ws) or 1.0
                ev_total = sum((w * t_i for w, (_, t_i) in zip(ws, valid_occ))) / w_sum
                cell_avg_std = math.sqrt(sum((w * (t_i - ev_total) ** 2 for w, (_, t_i) in zip(ws, valid_occ))) / w_sum)
                cell_avg_lo_occ = valid_occ[0][0]
                facts['all_cell_avg_locked'] = cell_avg_std < 25000.0
                occ_tag = f'估{est_occ:.0f}格'
            else:
                ev_total = avg_f * est_occ
                cell_avg_std = avg_f * sigma_occ
                cell_avg_lo_occ = lo_occ
                facts['all_cell_avg_locked'] = sigma_occ < 0.5
                occ_tag = f'估{est_occ:.0f}格'
            notes.append(f'每格均{avg_f / 10000:.2f}万({occ_tag})')
            clue_impacts.append(f'全场每格均价 {avg_f:,.2f} × {occ_tag} → 全场明牌总值 {ev_total / 10000:.2f}万'.replace('.00,', ','))
        if state.get('est_low'):
            ev_total = max(ev_total, float(state['est_low']))
        unk_ratio = min(1.0, raw_eff_unk_for_ratio / 120.0)
        known_ratio = 1.0 - unk_ratio
        spent_now = min(float(state.get('spent') or 0), 160000.0)
        if cell_avg_active:
            avg_f, _ = facts.get('all_cell_avg_info') or (float(facts['all_cell_avg']), False)
            known_ratio = max(known_ratio, 1.0 if facts.get('all_cell_avg_locked') else 0.95)
            box_std = float(cell_avg_std)
            hard_floor = min(ev_total, max(float(min_rev), float(state.get('est_low') or 0), avg_f * float(cell_avg_lo_occ)))
            p15_val = max(hard_floor, ev_total - 1.05 * box_std)
            target_cap = ev_total - rule.entry_fee - spent_now - 0.35 * box_std
            tail_safe_cap = p15_val + LOSS_TOL_BASE - rule.entry_fee - spent_now
            raw_cap = max(0.0, min(target_cap, tail_safe_cap))
        else:
            rev_var = sum(item_vars.values())
            eff_unk_std_f = agent_cfg.unk_std_factor if agent_cfg.unk_std_factor is not None else vp.unk_std_factor
            eff_p15_z = agent_cfg.p15_z_score if agent_cfg.p15_z_score is not None else vp.p15_z_score
            unk_std = ev_unk * vp.unk_std_factor_s_known if 'S' in eff_rarity_total else ev_unk * eff_unk_std_f
            box_std = float((rev_var + unk_std ** 2) ** 0.5)
            hard_floor = min(ev_total, max(float(min_rev), float(state.get('est_low') or 0)))
            p15_val = max(hard_floor, ev_total - eff_p15_z * box_std)
            s_base, s_slope = rule.safety_miyabi_r3 if agent_mode == 'miyabi' and eff_round >= 3 else rule.safety_general
            if agent_cfg.safety_base is not None:
                if agent_mode != 'miyabi' or eff_round >= 3:
                    s_base = agent_cfg.safety_base
            if agent_cfg.safety_slope is not None:
                if agent_mode != 'miyabi' or eff_round >= 3:
                    s_slope = agent_cfg.safety_slope
            safety = s_base - s_slope * unk_ratio
            if agent_mode == 'nangong_yu' and nangong_large_cnt >= 2 and agent_cfg.nangong_big_box_boost > 0:
                safety = min(0.95, safety + agent_cfg.nangong_big_box_boost)
            if agent_mode == 'wanzhou' and box_std <= agent_cfg.wanzhou_lock_std_threshold and agent_cfg.wanzhou_lock_safety_boost > 0:
                safety = min(0.95, safety + agent_cfg.wanzhou_lock_safety_boost)
                notes.append('挽昼高阶锁值')
            if known_ratio < 0.48:
                safety = max(0.45, safety - (0.48 - known_ratio) * 0.55)
            if risk_mode == 'neutral':
                invested = rule.entry_fee + spent_now
                raw_cap = max(0.0, ev_total - invested)
                if hard_floor > invested:
                    raw_cap = max(raw_cap, hard_floor - invested)
            elif eff_tier == 'vip':
                if risk_mode == 'aggressive':
                    vip_s_boost, vip_std_k, vip_tol_lo, vip_tol_hi = 0.04, 0.18, 1000000.0, 1350000.0
                else:
                    vip_s_boost, vip_std_k, vip_tol_lo, vip_tol_hi = 0.0, 0.1, LOSS_TOL_BASE, LOSS_TOL_BIG
                eff_safety = min(0.97, safety + vip_s_boost)
                target_cap = ev_total * eff_safety + (vip_std_k * box_std if known_ratio >= 0.48 else 0.0)
                if known_ratio >= 0.5 and hard_floor > 0:
                    target_cap = max(target_cap, hard_floor * 0.985 + max(0.0, ev_total - hard_floor) * 0.66)
                p_big_win = 0.0
                if box_std > 1.0:
                    z_big = (ev_total - target_cap - rule.entry_fee - spent_now - BIG_WIN_PROFIT) / box_std
                    p_big_win = 0.5 * (1.0 + math.erf(z_big / math.sqrt(2.0)))
                big_w = min(1.0, max(0.0, (p_big_win - 0.55) / 0.25))
                max_loss_tol = vip_tol_lo + (vip_tol_hi - vip_tol_lo) * big_w
                tail_safe_cap = p15_val + max_loss_tol - rule.entry_fee - spent_now
                raw_cap = min(target_cap, tail_safe_cap)
                if hard_floor > rule.entry_fee:
                    raw_cap = max(raw_cap, hard_floor * 0.985)
                if big_w > 0.0 and target_cap > p15_val + vip_tol_lo - rule.entry_fee - spent_now:
                    notes.append(f'博大胜(P≥100万={p_big_win * 100:.0f}%)容亏{max_loss_tol / 10000:.0f}万')
            else:
                spent_mid = min(float(state.get('spent') or 0), 80000.0)
                mid_cfg = vp.get_mid_risk(risk_mode)
                eff_opp_rate = agent_cfg.rebate_opportunity_rate if agent_cfg.rebate_opportunity_rate is not None else vp.rebate_opportunity_rate
                opp_cost = min(vp.rebate_opportunity_cap, ev_total * eff_opp_rate) if eff_opp_rate > 0 else 0.0
                eff_min_round = agent_cfg.min_round_for_boost if agent_cfg.min_round_for_boost is not None else mid_cfg.min_round_for_boost
                eff_min_known = agent_cfg.min_known_for_boost if agent_cfg.min_known_for_boost is not None else mid_cfg.min_known_for_boost
                allow_agg = mid_cfg.use_aggressive_branch and eff_round >= eff_min_round and (
                    eff_min_round <= 1 or known_ratio >= eff_min_known
                )
                if allow_agg:
                    mid_s_boost = mid_cfg.safety_boost
                    mid_std_k = mid_cfg.std_k
                    mid_tol_lo = mid_cfg.tol_lo
                    mid_tol_hi = mid_cfg.tol_hi
                    eff_safety = min(0.97, safety + mid_s_boost)
                    target_cap = ev_total * eff_safety + (mid_std_k * box_std if known_ratio >= eff_min_known else 0.0) - rule.entry_fee - spent_mid - opp_cost
                    if known_ratio >= 0.5 and hard_floor > 0:
                        target_cap = max(target_cap, hard_floor * 0.985 + max(0.0, ev_total - hard_floor) * 0.68 - rule.entry_fee - spent_mid - opp_cost)
                    p_big_mid = 0.0
                    if box_std > 1.0:
                        z_bm = (ev_total - target_cap - rule.entry_fee - spent_mid - mid_cfg.big_win_target) / box_std
                        p_big_mid = 0.5 * (1.0 + math.erf(z_bm / math.sqrt(2.0)))
                    big_wm = min(1.0, max(0.0, (p_big_mid - 0.5) / 0.25))
                    mid_loss_tol = mid_tol_lo + (mid_tol_hi - mid_tol_lo) * big_wm
                    tail_safe_cap = p15_val + mid_loss_tol - rule.entry_fee - spent_mid
                    raw_cap = min(target_cap, tail_safe_cap)
                    notes.append(f'容亏{mid_loss_tol / 10000:.0f}万博大包')
                else:
                    target_cap = ev_total * safety - rule.entry_fee - spent_mid - opp_cost
                    if known_ratio >= 0.5 and hard_floor > 0:
                        target_cap = max(target_cap, hard_floor * 0.985 + max(0.0, ev_total - hard_floor) * 0.62 - rule.entry_fee - spent_mid - opp_cost)
                    tail_safe_cap = p15_val + vp.get_mid_risk('conservative').tol_lo - rule.entry_fee - spent_mid
                    raw_cap = min(target_cap, tail_safe_cap)
                if hard_floor > rule.entry_fee + spent_mid:
                    raw_cap = max(raw_cap, hard_floor - rule.entry_fee - spent_mid)
        max_bid = rule.snap_max_bid(raw_cap, detected_step=state.get('bid_step') or 0)
        dark_components = dict(
            policy='conditional_rarity' if conditional_dark_value else 'legacy',
            estimated_occupied_cells=round(raw_eff_unk_for_ratio, 1),
            residual_cells=round(eff_unk, 1), residual_cell_value=round(residual_cell_ev),
            clue_value=round(clue_bonus), priced_rarities=sorted(dark_value_grades) if dark_value_grades is not None else None,
        )
        return dict(tier=eff_tier, tier_name=rule.name, strategy_id=self.strategy_id, ev_revealed=round(ev_rev), ev_unknown=round(ev_unk), ev_total=round(ev_total), p15=round(p15_val), box_std=round(box_std), known_pct=round(known_ratio * 100), unknown_cells=board['unknown_cells'], eff_unknown=round(eff_unk, 1), dark_components=dark_components, counts=dict(colored_counts), exact_count=exact_cnt, implicit_exact_count=len(implicit_exact_idxs), max_bid=max_bid, raw_cap=round(raw_cap), notes=notes, clue_impacts=clue_impacts, facts={k: sorted(v) if isinstance(v, set) else v for k, v in facts.items()
             if not k.endswith('_info')}, eff_round=eff_round)

    def score_clue(self, text, agent_mode='general', ctx=None):
        sc, why = score_clue(text, agent_mode=agent_mode, ctx=ctx)
        if self.strategy.engine == "exact_calc":
            return role_clue_score_adjust(text, sc, why, agent_mode, ctx)
        return sc, why

    def clue_max_bid(self, score, tier='mid', cur_bid=0, next_bid=0, ev_total=0.0, spent=0, agent_mode='general', clue_text='', uncertainty=None, is_clue_bid=False):
        '''按场次规则、当前盲盒规模、本局已花沉没成本与线索自身加价幅度计算合理的竞拍上限'''

        rule = self.get_tier_rule(tier)
        if self.strategy.engine == "exact_calc" and clue_text and uncertainty is not None:
            cfg = self.strategy.exact_calc or {}
            return exact_calc_clue_max_bid(
                text=clue_text,
                base_score=score,
                ev_total=ev_total,
                uncertainty=uncertainty,
                spent=spent,
                tier=tier,
                agent_mode=agent_mode,
                is_clue_bid=is_clue_bid,
                info_coeff=float(cfg.get("info_coeff", 0.075)),
                hard_cap=rule.clue_hard_max,
            )
        adj_score = score
        if is_clue_bid and agent_mode == 'severian' and score > 0:
            # Skill 6 (赛维里安 · 额外揭示): 拍得线索额外揭示2件完整信息
            adj_score = min(100.0, score + 18.0)
        agent_cfg = self.strategy.valuation.get_agent_config(agent_mode)
        if agent_cfg.clue_bid_mult != 1.0 and score < agent_cfg.clue_bid_high_score:
            adj_score = score * agent_cfg.clue_bid_mult
        if tier == 'vip':
            if spent >= 85000:
                adj_score = score * (0.55 if score < 80 else 0.72)
            elif spent >= 50000 and score < 78:
                adj_score = score * 0.75
        elif spent >= 20000:
            adj_score = score * (0.48 if score < 75 else 0.68)
        elif spent >= 12000 and score < 72:
            adj_score = score * 0.7
        return rule.clue_max_bid(adj_score, cur_bid=cur_bid, next_bid=next_bid, ev_total=ev_total)

    def advise(self, state, text_clues=None, agent_mode='general', max_round=0, tier='mid', ui_ctx=None, risk_mode='conservative'):
        '''综合当前状态、文字线索与界面上下文，输出从匹配到结算的全流程操作提示与估值建议'''

        ui_ctx = ui_ctx or {}
        stage = state['stage']
        if build_config.MID_ONLY:
            inferred_t = tier_rules.infer_tier_from_state(state)
            is_vip_detected = inferred_t == 'vip' or state.get('lobby_tier') == 'vip' or bool(ui_ctx.get('vip_latched'))
            if is_vip_detected:
                return dict(headline='🚫 本测试版仅支持「新贵场」，不支持富豪场！', detail='已自动停止富豪场估值与出价提示；请退回大厅切换至「新贵场 (50,000)」使用', color='#ff5555', ev=None)
            lobby_agent = state.get('lobby_agent')
            if (lobby_agent and lobby_agent not in AGENT_NAMES) or ui_ctx.get('unsupported_agent_latched'):
                return dict(headline='🚫 当前代理人未适配', detail='请在选场大厅选择星见雅、南宫羽或挽昼。', color='#ffaa44', ev=None)
            tier = 'mid'
            agent_mode = lobby_agent or (agent_mode if agent_mode in AGENT_NAMES else DEFAULT_AGENT)
        rule_hint = self.get_tier_rule(tier)
        if stage == 'lobby':
            if ui_ctx.get('entering_room'):
                return dict(headline='⏳ 准备就绪，正在进入对局房间…', detail='全员确认后有 1~2 秒加载延迟，无需重复点击', color='#66d9ef', ev=None)
            target_tier = getattr(self.strategy, 'target_tier', None)
            lobby_tier = state.get('lobby_tier')
            if target_tier == 'vip' and lobby_tier in ('low', 'mid'):
                return dict(
                    headline='🔄 请切换至「富豪场」',
                    detail=f'当前策略：{self.strategy.name} | 请在大厅选择「富豪场」后再开始匹配',
                    color='#ffaa44',
                    ev=None,
                )
            if target_tier == 'mid' and lobby_tier in ('low', 'vip'):
                return dict(
                    headline='🔄 请切换至「新贵场」',
                    detail=f'当前策略：{self.strategy.name} | 请在大厅选择「新贵场」后再开始匹配',
                    color='#ffaa44',
                    ev=None,
                )
            if target_tier is None and lobby_tier == 'low':
                return dict(
                    headline='🔄 请切换至「新贵场」',
                    detail='大众场暂不支持估值，请切换至新贵场或富豪场后再开始匹配',
                    color='#ffaa44',
                    ev=None,
                )
            if ui_ctx.get('was_declined'):
                reason_d = ui_ctx.get('decline_reason') or '有人拒绝或超时未接受'
                return dict(headline=f'🔄 {reason_d} → 请重新点右下角「匹配」', detail=f'当前配置：{rule_hint.name} | 确认选场无误后重新匹配', color='#ffaa44', ev=None)
            return dict(headline='👉 请点击右下角「匹配」开始对局', detail=f'当前配置：{rule_hint.name} | 支持自动识别场次与代理人技能', color='#ffd966', ev=None)
        if stage == 'matching':
            return dict(headline='⏳ 正在匹配对手，请稍候…', detail=f'当前排队：{rule_hint.name} | 匹配成功后将提示您点确认', color='#66d9ef', ev=None)
        if stage == 'match_found':
            if state.get('any_declined'):
                return dict(headline='⚠️ 有玩家点击了拒绝，即将退回大厅重排…', detail='退回大厅后将提示您重新点击「匹配」', color='#ffaa44', ev=None)
            if state.get('self_ready'):
                return dict(headline='✅ 已确认准备，等待其他玩家确认…', detail='若有人超时或拒绝，退回大厅后会自动提醒重排', color='#66d9ef', ev=None)
            return dict(headline='🔔 匹配成功！请点击下方「准备」确认入场', detail=f'全员准备后进入对局（{rule_hint.name}）', color='#55ff88', ev=None)
        if stage == 'stage_popup':
            hint = f'（{state['popup_hint']}）' if state.get('popup_hint') else ''
            return dict(headline='👆 环节提示弹窗 → 请点击空白区域关闭', detail=f'当前进入新环节{hint}，点击屏幕空白处继续', color='#ffd966', ev=None)
        if stage == 'other':
            return dict(headline='等待进入拍卖大亨界面…', detail='进入选场大厅后将引导匹配与对局操作', color='#aaaaaa', ev=None)
        if stage == 'settle':
            s = state['settle'] or {}
            bv = s.get('box_value')
            bv_txt = f'真值 {bv / 10000:.1f}万' if bv else '结算数据'
            if not ui_ctx.get('settle_reveal_stable'):
                return dict(headline='⏳ 等待盲盒揭晓完成', detail='结算估值连续 3 秒未变化后再继续', color='#66d9ef', ev=None)
            if ui_ctx.get('settle_can_continue') and not ui_ctx.get('settle_saved'):
                return dict(headline=f'🏁 盲盒揭晓完成 | {bv_txt}', detail='点击「下一步」返回大厅', color='#55ff88', ev=None)
            last_pnl = ui_ctx.get('last_my_pnl')
            last_ev_v = ui_ctx.get('last_pred_ev')
            err_detail = '点击「下一步」返回大厅继续匹配'
            if bv and last_ev_v:
                diff_w = (last_ev_v - bv) / 10000.0
                pct_e = abs(last_ev_v - bv) / max(1, bv) * 100.0
                err_detail = f'本局估值 {last_ev_v / 10000:.1f}万（估差 {diff_w:+.1f}万 / {pct_e:.1f}%） | 点击「下一步」继续'
            if ui_ctx.get('settle_saved'):
                pnl_tag = f'本局 {last_pnl / 10000:+.1f}万 | ' if last_pnl is not None else '本局已记录 | '
                h_col = '#55ff88' if last_pnl is None or last_pnl >= 0 else '#ffaa44'
                return dict(headline=f'🏁 {pnl_tag}{bv_txt} → 请点下方「下一步」', detail=err_detail, color=h_col, ev=None)
            return dict(headline=f'⏳ 正在开箱统计并保存（{bv_txt}）…', detail='正在识别结算棋盘并保存本局', color='#66d9ef', ev=None)
        ev = self.evaluate_board(state, text_clues, agent_mode=agent_mode, max_round=max_round, tier=tier, risk_mode=risk_mode)
        if not ev:
            return dict(headline='解析棋盘中…', detail='', color='#aaaaaa', ev=None)
        eff_tier = ev['tier']
        rule = self.get_tier_rule(eff_tier)
        ev_w = ev['ev_total'] / 10000.0
        cap_w = ev['max_bid'] / 10000.0
        cnt = ev['counts']
        u_str = f'  灰:{cnt['U']}' if cnt.get('U', 0) > 0 else ''
        note_str = ' | ' + ','.join(ev['notes'][:3]) if ev.get('notes') else ''
        summary = f'[{rule.name}] 估 {ev_w:.0f}万 | 上限 {cap_w:.0f}万 | 揭示 {ev['known_pct']}%{note_str}\nZ:{cnt.get('Z', 0)}  S:{cnt.get('S', 0)}  A:{cnt.get('A', 0)}  B:{cnt.get('B', 0)}  C:{cnt.get('C', 0)}{u_str}  暗格:{ev['unknown_cells']}'
        if stage == 'buy':
            clues = state.get('clues') or []
            if any((c.get('bought') for c in clues)):
                if ui_ctx.get('unsynced_bid_clue'):
                    return dict(headline='📋 上轮拍得竞拍线索 → 请点下方「线索」同步数值后再继续', detail=summary, color='#ffd966', ev=ev)
                if state.get('can_continue', True):
                    return dict(headline='✅ 本轮已买线索 → 请点右下角「继续」', detail=summary, color='#55ff88', ev=ev)
                return dict(headline='⏳ 已点继续，等待其他玩家…', detail=summary, color='#aaaaaa', ev=ev)
            if self.strategy.engine == 'exact_calc':
                quoted = evaluate_exact_calc_offers(self, state, text_clues, agent_mode, ev, stage='buy')
                if quoted:
                    lines_q = []
                    for r_i, q in enumerate(quoted, 1):
                        g_v = q.get('gross')
                        g_txt = f'收益{g_v:,}' if g_v is not None else '待算'
                        rsn = q.get('reason') or q.get('detail') or ''
                        lines_q.append(f"{r_i}. 第{q['slot']}条({g_txt}{' · ' + rsn if rsn else ''}) {q.get('text', '')}")
                    q_block = '\n'.join(lines_q)
                    top = quoted[0]
                    price = top.get('cost')
                    gross = int(top.get('gross') or 0)
                    worth_ok = bool(top.get('eligible')) and not top.get('redundant') and (
                        price is None or price == 0 or gross > price
                    )
                    if not worth_ok:
                        why_s = top.get('reason') or top.get('detail') or (
                            f'预期收益 {gross:,} ≤ 售价 {price:,}' if price else '无正收益线索'
                        )
                        if ui_ctx.get('unsynced_bid_clue'):
                            return dict(headline='📋 上轮拍得竞拍线索 → 请先点下方「线索」同步后再点继续', detail=f'{why_s}\n{q_block}\n{summary}', color='#ffd966', ev=ev)
                        h_skip = '⏭ 本轮无正收益线索，建议不买 → 直接点右下角「继续」' if state.get('can_continue', True) else '⏳ 已点继续，等待其他玩家…'
                        return dict(headline=h_skip, detail=f'{why_s}\n{q_block}\n{summary}', color='#aaaaaa', ev=ev)
                    p_tag = f' ({price:,})' if price else ''
                    rsn_t = top.get('reason') or f'预期收益 {gross:,}'
                    return dict(headline=f"🛒 建议买第 {top['slot']} 条{p_tag} ({rsn_t})", detail=f'{q_block}\n{summary}', color='#ffd966', ev=ev)
                return dict(headline='线索购买阶段', detail=summary, color='#ffd966', ev=ev)
            spent_now = state.get('spent') or 0
            candidates = []
            for i, c in enumerate(clues):
                if c['text']:
                    sc, why = self.score_clue(c['text'], agent_mode, ev)
                    price = c.get('price')
                    unc = (ev.get('dark_components') or {}).get('uncertainty')
                    max_worth = int(self.clue_max_bid(sc, tier=eff_tier, ev_total=ev['ev_total'], spent=spent_now, agent_mode=agent_mode, clue_text=c['text'], uncertainty=unc) * 1.2)
                    min_buy_sc = 15 if eff_tier == 'vip' else 24
                    if agent_mode == 'pelois' and price == 0:
                        worth_ok = sc > 0
                    else:
                        worth_ok = sc > min_buy_sc and (price is None or max_worth >= price)
                    net_score = sc - (price / 1000.0 if price else 0.0) * (0.45 if eff_tier == 'vip' else 0.9)
                    candidates.append((worth_ok, net_score, sc, why, i + 1, c['text'], price, max_worth))
            if candidates:
                candidates.sort(key=(lambda x: (-int(x[0]), -x[1], -x[2])))
                worth_ok, _, sc, why, idx, txt, price, max_worth = candidates[0]
                if not worth_ok:
                    reason_skip = f'售 {price:,} > 估值预算 {max_worth:,}' if sc > min_buy_sc and price else f'最高分仅第 {idx} 条 ({why})'
                    if ui_ctx.get('unsynced_bid_clue'):
                        h_skip = '📋 上轮拍得竞拍线索 → 请先点下方「线索」同步后再点继续'
                        return dict(headline=h_skip, detail=f'{reason_skip}\n{summary}', color='#ffd966', ev=ev)
                    if ev['facts'].get('all_cell_avg') is not None:
                        h_skip = '🔒 每格均价已锁全场总值，无需再买线索 → 点「继续」' if state.get('can_continue', True) else '⏳ 已点继续，等待其他玩家…'
                        return dict(headline=h_skip, detail=f'{reason_skip}\n{summary}',
                                    color='#55ff88' if state.get('can_continue', True) else '#aaaaaa', ev=ev)
                    if state.get('can_continue', True):
                        h_skip = '⏭ 本轮性价比不足，建议不买 → 直接点右下角「继续」'
                    else:
                        h_skip = '⏳ 已点继续，等待其他玩家…'
                    return dict(headline=h_skip, detail=f'{reason_skip}\n{summary}', color='#aaaaaa', ev=ev)
                p_tag = f' ({price:,})' if price else ''
                return dict(headline=f'🛒 建议买第 {idx} 条{p_tag} ({why})', detail=f'{txt}\n{summary}', color='#ffd966', ev=ev)
            return dict(headline='线索购买阶段', detail=summary, color='#ffd966', ev=ev)
        if stage == 'final_bid':
            bids = state.get('bids') or []
            cur_max = max(bids) if bids else 0
            next_bid = rule.next_valid_bid(cur_max, detected_step=state.get('bid_step') or 0)
            low_info = ev['known_pct'] < 48
            if state.get('is_leading'):
                warn = ' [盲拍慎跟]' if low_info else ''
                return dict(headline=f'👑 已领先 ({cur_max / 10000:.1f}万){warn} | 上限 {cap_w:.1f}万'.replace('.0万', '万'),
                            detail=summary, color='#55ff88' if not low_info else '#ffd966', ev=ev)
            if not state.get('final_can_raise', True):
                return dict(headline=f'🔒 加价按钮已变灰（已截止或次数用尽） | 上限 {cap_w:.1f}万'.replace('.0万', '万'), detail=summary, color='#aaaaaa', ev=ev)
            if next_bid <= ev['max_bid']:
                eff_timer = state.get('timer')
                if eff_timer is None:
                    eff_timer = ui_ctx.get('est_timer')
                captured_at = ui_ctx.get('final_bid_captured_at')
                if eff_timer is not None and captured_at:
                    eff_timer = max(0, math.ceil(eff_timer - max(0.0, monotonic() - captured_at)))
                if eff_timer == 0:
                    return dict(headline=f'🔒 出价时间已结束 | 上限 {cap_w:.1f}万'.replace('.0万', '万'),
                                detail=summary, color='#aaaaaa', ev=ev)
                final_bid_seconds = ui_ctx.get('final_bid_seconds', FINAL_BID_SNIPE_SECONDS)
                if eff_timer is None or eff_timer > final_bid_seconds:
                    countdown = f'剩{eff_timer}s，' if eff_timer is not None else '等待倒计时'
                    t_hint = f'{countdown}≤{final_bid_seconds}s再出价'
                    return dict(
                        headline=f'⏳ 暂不出价({t_hint}) | 计划跟到 {next_bid / 10000:.1f}万 (上限 {cap_w:.1f}万)'.replace('.0万', '万'),
                        detail=summary,
                        color='#66d9ef',
                        ev=ev,
                    )
                prefix = f'⚠️ 早开盘(仅明{ev["known_pct"]}%) 最后{eff_timer}s 可跟到' if low_info else f'⚡ 最后{eff_timer}s！可跟到'
                return dict(headline=f'{prefix} {next_bid / 10000:.1f}万 (上限 {cap_w:.1f}万)'.replace('.0万', '万'),
                            detail=summary, color='#ffd966' if low_info else '#55ff88', ev=ev,
                            final_bid_seconds_left=eff_timer)
            if low_info:
                return dict(headline=f'🛑 放弃！早开盘(仅明{ev['known_pct']}%) 下口 {next_bid / 10000:.1f}万 > 上限 {cap_w:.1f}万（等分25%）'.replace('.0万', '万'), detail=summary, color='#ff8844', ev=ev)
            return dict(headline=f'🛑 放弃！下口 {next_bid / 10000:.1f}万 > 上限 {cap_w:.1f}万（等分25%）'.replace('.0万', '万'), detail=summary, color='#ff6666', ev=ev)
        if stage == 'clue_bid':
            if self.strategy.engine == 'exact_calc':
                quoted = evaluate_exact_calc_offers(self, state, text_clues, agent_mode, ev, stage='clue_bid')
                if quoted:
                    ranked_q = []
                    for q in quoted:
                        gross = int(q.get('gross') or 0)
                        cap = 0 if (not q.get('eligible') or (q.get('redundant') and gross <= 0)) else min(rule.clue_hard_max, (gross // 500) * 500)
                        ranked_q.append((q, cap))
                    rank_lines = [
                        f"{r_i}. 选项{q['slot']} -> 上限{cap}" + (f" ({q.get('reason') or q.get('detail')})" if (q.get('reason') or q.get('detail')) else '')
                        for r_i, (q, cap) in enumerate(ranked_q, 1)
                    ]
                    rank_block = '\n'.join(rank_lines)
                    playable = [(q, cap) for q, cap in ranked_q if q.get('btn_ok', True) and cap > 0 and (q.get('next_bid', 0) == 0 or q.get('next_bid', 0) <= cap)]
                    if playable:
                        q0, cap0 = playable[0]
                        return dict(headline=f"🔨 选 选项{q0['slot']} -> 上限{cap0}", detail=f'{rank_block}\n{summary}', color='#ffd966', ev=ev)
                    return dict(headline='⏸ 无需加价（三条上限见下方）', detail=f'{rank_block}\n{summary}', color='#aaaaaa', ev=ev)
                return dict(headline=f'线索拍卖 | 估 {ev_w:.0f}万 | 上限 {cap_w:.1f}万'.replace('.0万', '万'), detail=summary, color='#dddddd', ev=ev)
            cbids = state.get('clue_bids') or []
            if self.strategy.engine == 'exact_calc':
                quoted = evaluate_exact_calc_offers(self, state, text_clues, agent_mode, ev, stage='buy')
                if quoted:
                    lines_q = []
                    for r_i, q in enumerate(quoted, 1):
                        g_v = q.get('gross')
                        g_txt = f'收益{g_v:,}' if g_v is not None else '待算'
                        rsn = q.get('reason') or q.get('detail') or ''
                        lines_q.append(f"{r_i}. 第{q['slot']}条({g_txt}{' · ' + rsn if rsn else ''}) {q.get('text', '')}")
                    q_block = '\n'.join(lines_q)
                    top = quoted[0]
                    price = top.get('cost')
                    gross = int(top.get('gross') or 0)
                    worth_ok = bool(top.get('eligible')) and not top.get('redundant') and (
                        price is None or price == 0 or gross > price
                    )
                    if not worth_ok:
                        why_s = top.get('reason') or top.get('detail') or (
                            f'预期收益 {gross:,} ≤ 售价 {price:,}' if price else '无正收益线索'
                        )
                        if ui_ctx.get('unsynced_bid_clue'):
                            return dict(headline='📋 上轮拍得竞拍线索 → 请先点下方「线索」同步后再点继续', detail=f'{why_s}\n{q_block}\n{summary}', color='#ffd966', ev=ev)
                        h_skip = '⏭ 本轮无正收益线索，建议不买 → 直接点右下角「继续」' if state.get('can_continue', True) else '⏳ 已点继续，等待其他玩家…'
                        return dict(headline=h_skip, detail=f'{why_s}\n{q_block}\n{summary}', color='#aaaaaa', ev=ev)
                    p_tag = f' ({price:,})' if price else ''
                    rsn_t = top.get('reason') or f'预期收益 {gross:,}'
                    return dict(headline=f"🛒 建议买第 {top['slot']} 条{p_tag} ({rsn_t})", detail=f'{q_block}\n{summary}', color='#ffd966', ev=ev)
                return dict(headline='线索购买阶段', detail=summary, color='#ffd966', ev=ev)
            spent_now = state.get('spent') or 0
            ranked = []
            for i, c in enumerate(cbids):
                if c['text']:
                    sc, why = self.score_clue(c['text'], agent_mode, ev)
                    cur = c.get('cur_bid', 0)
                    nxt = c.get('next_bid') or 0
                    unc = (ev.get('dark_components') or {}).get('uncertainty')
                    cap = self.clue_max_bid(sc, tier=eff_tier, cur_bid=cur, next_bid=nxt, ev_total=ev['ev_total'], spent=spent_now, agent_mode=agent_mode, clue_text=c['text'], uncertainty=unc, is_clue_bid=True)
                    btn_ok = bool(c.get('btn_enabled', True))
                    ranked.append((sc, cap, i + 1, cur, nxt, btn_ok))
            ranked.sort(key=(lambda x: (-x[0], -x[1], x[4], x[2])))
            rank_lines = [
                f'{r_i}. 选项{idx} -> 上限{cap}'
                for r_i, (sc, cap, idx, cur, nxt, btn_ok) in enumerate(ranked, 1)
            ]
            rank_block = '\n'.join(rank_lines)
            playable = [x for x in ranked if x[5] and x[1] > 0 and (x[4] == 0 or x[4] <= x[1])]
            if playable:
                _, cap, idx, _, _, _ = playable[0]
                return dict(headline=f'🔨 选 选项{idx} -> 上限{cap}', detail=f'{rank_block}\n{summary}', color='#ffd966', ev=ev)
            if ranked:
                if ev['facts'].get('all_cell_avg') is not None:
                    return dict(headline='🔒 每格均价已锁全场总值，无需竞拍其他线索', detail=f'{rank_block}\n{summary}', color='#55ff88', ev=ev)
                return dict(headline='⏸ 无需加价（三条上限见下方）', detail=f'{rank_block}\n{summary}', color='#aaaaaa', ev=ev)
            return dict(headline=f'线索拍卖 | 估 {ev_w:.0f}万 | 上限 {cap_w:.1f}万'.replace('.0万', '万'), detail=summary, color='#dddddd', ev=ev)
        if stage == 'clue_log':
            if state.get('log_on_table_tab'):
                return dict(headline='👉 当前在表格页 → 请点左上方「记录」页签让我读线索', detail=summary, color='#ffd966', ev=ev)
            n = len(text_clues or [])
            return dict(headline=f'✅ 已记录全部 {n} 条线索！请点右上角「✕」返回', detail=f'返回棋盘后再点击右下角「继续」\n{summary}', color='#55ff88', ev=ev)
        if stage == 'public':
            pcs = state.get('public_clues') or ([state['public_clue']] if state.get('public_clue') else [])
            pub_show = '已读取：' + '；'.join(pcs) + '\n' if pcs else ''
            if not pcs and not ui_ctx.get('public_synced'):
                return dict(headline='⏳ 正在自动读取公共线索…', detail=summary, color='#66d9ef', ev=ev)
            if state.get('can_continue', True):
                return dict(headline='✅ 公共线索已自动读取 → 请点右下角「继续」', detail=f'{pub_show}{summary}', color='#55ff88', ev=ev)
            return dict(headline='⏳ 公共线索已记录，等待其他玩家…', detail=f'{pub_show}{summary}', color='#aaaaaa', ev=ev)
        if stage == 'rush':
            if ui_ctx.get('unsynced_bid_clue'):
                return dict(headline='📋 刚拍得竞拍线索 → 请点下方「线索」同步数值', detail=f'读完点右上角✕返回\n{summary}', color='#ffd966', ev=ev)
            return dict(headline=f'估 {ev_w:.0f}万 | 上限 {cap_w:.1f}万'.replace('.0万', '万'), detail=summary, color='#dddddd', ev=ev)
        return dict(headline=f'{stage} | 估 {ev_w:.0f}万 | 上限 {cap_w:.1f}万'.replace('.0万', '万'), detail=summary, color='#dddddd', ev=ev)
