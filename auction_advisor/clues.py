"""Clue text parsing and priority scoring."""

from functools import lru_cache
import re

from .catalog import CATEGORIES

# Precompiled regex patterns for hot clue normalization and parsing paths
_RE_DOT_THOUSANDS = re.compile(r'(?<=\d)\.(\d{3})(?!\d)')
_RE_LEAD_PRICE = re.compile(r'^[\d,\.]+(?:已达上限)?')
_RE_LEAD_NOISE = re.compile(r'^[口□■•·●○包个公竞抢拍人共线素索:]+')
_RE_BA_JIESHI = re.compile(r'^巴揭示')
_RE_SHI_SUOYOU = re.compile(r'^示所有')
_RE_LUNKUO = re.compile(r'轮[廊屑摩]')
_RE_WANZHENG = re.compile(r'完整信(?!息)')
_RE_TAIL_NOISE = re.compile(r'(?<=[廓类质息])[\d,\.]+(?:[已百]?达?上?限?|送)?.*$')
_RE_WEI_ZERO = re.compile(r'(?<=为)[Oo](?=[件格])')

_RE_SAFE_DOT = re.compile(r'\.(\d{3})(?!\d)')
_RE_BAD_COMMA = re.compile(r'\d,\d{1,2}(?!\d)')
_RE_SAFE_NUM = re.compile(r'^(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?$')
_RE_RAR_GRADE = re.compile(r'[ZSABC]级')

_RE_EXEC_PREFIX = re.compile(r'线[索素]')
_RE_REVEAL_CATS = re.compile(r'已?揭示((?:(?:战术装备|工业物资|日用服饰|珠宝饰品|音像文件|收藏纪念)[、,和与]?)+)品类下全部藏品的(完整信息|品质(?:与|和)品?类|品质(?:与|和)轮廓|品质)')
_RE_CAT_NAMES = re.compile(r'(战术装备|工业物资|日用服饰|珠宝饰品|音像文件|收藏纪念)')
_RE_CAT_OUTLINE = re.compile(r'^显示(战术装备|工业物资|日用服饰|珠宝饰品|音像文件|收藏纪念)类?藏品的轮廓$')
_RE_RAR_OUTLINE = re.compile(r'^(?:显示)?所有([ZSABC])级藏品的轮廓$')
_RE_ALL_OUTLINE = re.compile(r'^显示(?:所有|全部)藏品的轮廓$')
_RE_TOP_RAR_QUAL = re.compile(r'最高品质的?藏品的.*品质')
_RE_MAX_RARITY = re.compile(r'最高品质为([ZSABC])')
_RE_TOP_RAR_CELLS = re.compile(r'最高品质藏品的占格数为(\d+)格')
_RE_TOP_VAL_CELLS = re.compile(r'最高价值藏品的占格数为(\d+)格')
_RE_RAR_COUNT = re.compile(r'所有([ZSABC])级藏品的总?数量为(\d+)件')
_RE_TOTAL_COUNT = re.compile(r'^所有藏品的总?数量为(\d+)件')
_RE_RAR_CELLS = re.compile(r'所有([ZSABC])级藏品的总占格数为(\d+)格')
_RE_RAR_TOTAL = re.compile(r'所有([ZSABC])级藏品的总价值为([\d,\.]+)')
_RE_RAR_AVG = re.compile(r'所有([ZSABC])级藏品的平均单件价值为([\d,\.]+)')
_RE_CAT_TOTAL = re.compile(r'(战术装备|工业物资|日用服饰|珠宝饰品|音像文件|收藏纪念)类?藏品的总价值为([\d,\.]+)')
_RE_CAT_AVG = re.compile(r'(战术装备|工业物资|日用服饰|珠宝饰品|音像文件|收藏纪念)类?藏品的平均单件价值为([\d,\.]+)')
_RE_CELL_AVG_VAL = re.compile(r'(?:均价|价值|单价|价)?(?:为|:)([\d,\.]+)')
_RE_CELL_AVG_END = re.compile(r'([\d,]+(?:\.\d{1,2})?)$')
_RE_SIZE_AVG = re.compile(r'占格恰好为(\d+)格的藏品,?其平均单件(?:价值|价)?为([\d,\.]+)')
_RE_SINGLE_VAL = re.compile(r'藏品的价值为([\d,\.]+)')

_RE_NANGONG_OUTLINE = re.compile(r'^显示(?:珠宝饰品|收藏纪念)(?:类|品类)?(?:下|的)?(?:全部|所有)?藏品的轮廓$')
_RE_COUNT_N = re.compile(r'(\d+)件')
_RE_SIZE_K = re.compile(r'占格恰好为(\d+)格')


@lru_cache(maxsize=2048)
def normalize_clue_text(raw: str) -> str:
    '''统一清洗 OCR 线索文本：剥离价格/前缀噪点、修复常见形近字（乙级->Z级、日3级->B级、轮廊->轮廓、服饰日用->日用服饰等）'''

    if not raw:
        return ''
    t = raw.strip().replace('，', ',').replace('：', ':').replace(' ', '')
    t = _RE_DOT_THOUSANDS.sub(',\\1', t)
    t = _RE_LEAD_PRICE.sub('', t)
    t = _RE_LEAD_NOISE.sub('', t)
    t = _RE_BA_JIESHI.sub('已揭示', t)
    t = _RE_SHI_SUOYOU.sub('显示所有', t)
    t = t.replace('乙级', 'Z级').replace('2级', 'Z级').replace('日3级', 'B级').replace('已级', 'C级')
    t = t.replace('服饰日用', '日用服饰')
    t = _RE_LUNKUO.sub('轮廓', t)
    t = t.replace('信惠', '信息').replace('品质与类信息', '品质与品类信息')
    t = _RE_WANZHENG.sub('完整信息', t)
    t = t.replace('品装', '品类').replace('品质类', '品质和品类')
    t = _RE_TAIL_NOISE.sub('', t)
    t = _RE_WEI_ZERO.sub('0', t)
    return t.rstrip('。.；;')


def _safe_clue_int(num_str: str):
    '''解析线索中的整数，若存在逗号后不足3位的 OCR 漏字（如 23,05.56 或 0,850）则拒绝采用'''

    res = _safe_clue_float(num_str)
    return int(res[0]) if res is not None else None


@lru_cache(maxsize=1024)
def _safe_clue_float(num_str: str):
    '''解析线索精确数值（保留小数位如 193,585.71 以反推精确件数与总和），拦截逗号截断或前导 0, 错读'''

    clean = num_str.replace('，', ',').strip().rstrip('.')
    clean = _RE_SAFE_DOT.sub(',\\1', clean)
    if _RE_BAD_COMMA.search(clean) or clean.startswith('0,'):
        return
    m = _RE_SAFE_NUM.match(clean)
    if not m:
        return
    int_part = m.group(1).replace(',', '')
    dec_part = m.group(2)
    val = float(f'{int_part}.{dec_part}') if dec_part is not None else float(int_part)
    if val < 100.0:
        return
    return val, dec_part is not None


def _is_all_cell_avg_clue(norm: str) -> bool:
    '''识别『每个格子的平均价值 / 占格每格的均价 / 单位占格平均价值』等全场单格均价线索（排除N格单件均价、品类/品质均价与表头）'''

    if not norm or '格' not in norm:
        return False
    if any((x in norm for x in ('恰好', '单件', '总件数', '最高', '最多'))):
        return False
    if any((c in norm for c in CATEGORIES)) or _RE_RAR_GRADE.search(norm):
        return False
    return '均价' in norm or '平均' in norm


@lru_cache(maxsize=512)
def _parse_text_clues_cached(clue_tuple: tuple) -> dict:
    facts = dict(max_rarity=None, rarity_count={}, rarity_cells={}, rarity_total={}, rarity_avg={}, rarity_avg_info={}, cat_total={}, cat_avg={}, cat_avg_info={}, size_avg={}, size_avg_info={}, all_cell_avg=None, all_cell_avg_info=None, all_cell_avg_locked=False, total_item_count=None, big_item_vals=[], full_cats=set(), known_r_cats=set(), known_rc_cats=set(), known_ro_cats=set(), cat_outline_cats=set(), rar_outlines_shown=set(), all_outlines_shown=False, shown_max_rar_full=False, shown_max_val_full=False, shown_big_full=False, top_rarity_cells=None, top_value_cells=None, high_val_outline=0, high_rar_outline=0, big_outline=0, single_values=[], top_rar_values=set(), top_rar_quality_shown=False, top_val_qual=False, top_val_qual_solid=False, top_val_qual_cat=False)
    seen_norm = set()
    for raw in clue_tuple:
        t = normalize_clue_text(raw)
        if not t or t in seen_norm:
            continue
        seen_norm.add(t)
        if '?' in t or '？' in t:
            continue
        has_exec_prefix = bool(_RE_EXEC_PREFIX.search(raw)) or '已揭示' in t
        m = _RE_REVEAL_CATS.search(t)
        if m:
            cats_found = _RE_CAT_NAMES.findall(m.group(1))
            mode_s = m.group(2)
            for cat_name in cats_found:
                if mode_s == '完整信息':
                    facts['full_cats'].add(cat_name)
                elif '轮廓' in mode_s:
                    facts['known_ro_cats'].add(cat_name)
                    facts['known_r_cats'].add(cat_name)
                else:
                    facts['known_rc_cats'].add(cat_name)
                    facts['known_r_cats'].add(cat_name)
        m_co = _RE_CAT_OUTLINE.search(t)
        if m_co and has_exec_prefix:
            facts['cat_outline_cats'].add(m_co.group(1))
        m_ro = _RE_RAR_OUTLINE.search(t)
        if m_ro:
            facts['rar_outlines_shown'].add(m_ro.group(1))
        if _RE_ALL_OUTLINE.search(t) and has_exec_prefix:
            facts['all_outlines_shown'] = True
        if has_exec_prefix and '完整信息' in t:
            if '最高品质' in t:
                facts['shown_max_rar_full'] = True
            elif '最高价值' in t:
                facts['shown_max_val_full'] = True
            elif '占格最多' in t:
                facts['shown_big_full'] = True
        if '最高价值' in t and '轮廓' in t and '品质' not in t and '完整' not in t and has_exec_prefix:
            facts['high_val_outline'] += 1
        elif '最高品质' in t and '轮廓' in t and '完整' not in t and '品质和' not in t and '、品质' not in t and has_exec_prefix:
            facts['high_rar_outline'] += 1
        elif '占格最多' in t and '轮廓' in t and '品质' not in t and '完整' not in t and has_exec_prefix:
            facts['big_outline'] += 1
        if has_exec_prefix and _RE_TOP_RAR_QUAL.search(t):
            facts['top_rar_quality_shown'] = True
        if has_exec_prefix and '最高价值' in t and '品质' in t and '完整' not in t:
            facts['top_val_qual'] = True
            if '轮廓' in t:
                facts['top_val_qual_solid'] = True
            if '品类' in t:
                facts['top_val_qual_cat'] = True
        m = _RE_MAX_RARITY.search(t)
        if m:
            facts['max_rarity'] = m.group(1)
            if m.group(1) != 'Z':
                facts['rarity_count'].setdefault('Z', 0)
            continue
        m = _RE_TOP_RAR_CELLS.search(t)
        if m:
            facts['top_rarity_cells'] = int(m.group(1))
            continue
        m = _RE_TOP_VAL_CELLS.search(t)
        if m:
            facts['top_value_cells'] = int(m.group(1))
            continue
        m = _RE_RAR_COUNT.search(t)
        if m:
            facts['rarity_count'][m.group(1)] = int(m.group(2))
            continue
        m = _RE_TOTAL_COUNT.search(t)
        if m:
            facts['total_item_count'] = int(m.group(1))
            continue
        m = _RE_RAR_CELLS.search(t)
        if m:
            facts['rarity_cells'][m.group(1)] = int(m.group(2))
            continue
        m = _RE_RAR_TOTAL.search(t)
        if m:
            v = _safe_clue_int(m.group(2))
            if v is not None and v >= facts['rarity_total'].get(m.group(1), 0):
                facts['rarity_total'][m.group(1)] = v
            continue
        m = _RE_RAR_AVG.search(t)
        if m:
            vf = _safe_clue_float(m.group(2))
            prev_vf = facts['rarity_avg_info'].get(m.group(1))
            if vf is not None and (prev_vf is None or (vf[1] and not prev_vf[1]) or vf[0] >= prev_vf[0]):
                facts['rarity_avg'][m.group(1)] = int(vf[0])
                facts['rarity_avg_info'][m.group(1)] = vf
            continue
        m = _RE_CAT_TOTAL.search(t)
        if m:
            v = _safe_clue_int(m.group(2))
            if v is not None and v >= facts['cat_total'].get(m.group(1), 0):
                facts['cat_total'][m.group(1)] = v
            continue
        m = _RE_CAT_AVG.search(t)
        if m:
            vf = _safe_clue_float(m.group(2))
            prev_vf = facts['cat_avg_info'].get(m.group(1))
            if vf is not None and (prev_vf is None or (vf[1] and not prev_vf[1]) or vf[0] >= prev_vf[0]):
                facts['cat_avg'][m.group(1)] = int(vf[0])
                facts['cat_avg_info'][m.group(1)] = vf
            continue
        if _is_all_cell_avg_clue(t):
            m = _RE_CELL_AVG_VAL.search(t)
            if not m:
                m = _RE_CELL_AVG_END.search(t)
            if m:
                vf = _safe_clue_float(m.group(1))
                prev_cf = facts.get('all_cell_avg_info')
                if vf is not None and 500.0 <= vf[0] <= 450000.0:
                    if prev_cf is None or (vf[1] and not prev_cf[1]) or vf[0] >= prev_cf[0]:
                        facts['all_cell_avg'] = round(vf[0], 2) if vf[1] else int(vf[0])
                        facts['all_cell_avg_info'] = vf
            continue
        m = _RE_SIZE_AVG.search(t)
        if m:
            k_c = int(m.group(1))
            vf = _safe_clue_float(m.group(2))
            prev_sf = facts['size_avg_info'].get(k_c)
            if vf is not None and 1 <= k_c <= 12 and (prev_sf is None or (vf[1] and not prev_sf[1]) or vf[0] >= prev_sf[0]):
                facts['size_avg'][k_c] = int(vf[0])
                facts['size_avg_info'][k_c] = vf
            continue
        if '平均' not in t and '总价值' not in t:
            m = _RE_SINGLE_VAL.search(t)
            if not m:
                continue
            val = _safe_clue_int(m.group(1))
            if val is None:
                continue
            is_big_c = '占格最多' in t
            if is_big_c and val not in facts['big_item_vals']:
                facts['big_item_vals'].append(val)
            if '最高品质' in t:
                if 45000 <= val < 200000:
                    facts['max_rarity'] = facts['max_rarity'] or 'S'
                    facts['rarity_count']['Z'] = 0
            if not val >= 100000:
                continue
            if (val, is_big_c) not in facts['single_values']:
                facts['single_values'].append((val, is_big_c))
            if '最高品质' in t and val >= 200000:
                facts['top_rar_values'].add(val)
    for rr_zero, c_zero in list(facts['rarity_cells'].items()):
        if c_zero == 0:
            facts['rarity_count'].setdefault(rr_zero, 0)
    facts['z_count'] = facts['rarity_count'].get('Z')
    facts['s_count'] = facts['rarity_count'].get('S')
    facts['s_cells'] = facts['rarity_cells'].get('S')
    facts['low_cells'] = {r: c for r, c in facts['rarity_cells'].items() if r in ('B', 'C')}
    return facts


def parse_text_clues(clue_texts):
    '''从本局收集的文字线索中提取完备的结构化数学约束（含小数位均价与各类整类/全局轮廓约束）'''

    cached = _parse_text_clues_cached(tuple(clue_texts) if clue_texts else ())
    # Return fresh mutable containers so callers can freely mutate facts without polluting the cache
    return {
        'max_rarity': cached['max_rarity'],
        'rarity_count': dict(cached['rarity_count']),
        'rarity_cells': dict(cached['rarity_cells']),
        'rarity_total': dict(cached['rarity_total']),
        'rarity_avg': dict(cached['rarity_avg']),
        'rarity_avg_info': dict(cached['rarity_avg_info']),
        'cat_total': dict(cached['cat_total']),
        'cat_avg': dict(cached['cat_avg']),
        'cat_avg_info': dict(cached['cat_avg_info']),
        'size_avg': dict(cached['size_avg']),
        'size_avg_info': dict(cached['size_avg_info']),
        'all_cell_avg': cached['all_cell_avg'],
        'all_cell_avg_info': cached['all_cell_avg_info'],
        'all_cell_avg_locked': cached['all_cell_avg_locked'],
        'total_item_count': cached['total_item_count'],
        'big_item_vals': list(cached['big_item_vals']),
        'full_cats': set(cached['full_cats']),
        'known_r_cats': set(cached['known_r_cats']),
        'known_rc_cats': set(cached['known_rc_cats']),
        'known_ro_cats': set(cached['known_ro_cats']),
        'cat_outline_cats': set(cached['cat_outline_cats']),
        'rar_outlines_shown': set(cached['rar_outlines_shown']),
        'all_outlines_shown': cached['all_outlines_shown'],
        'shown_max_rar_full': cached['shown_max_rar_full'],
        'shown_max_val_full': cached['shown_max_val_full'],
        'shown_big_full': cached['shown_big_full'],
        'top_rarity_cells': cached['top_rarity_cells'],
        'top_value_cells': cached['top_value_cells'],
        'high_val_outline': cached['high_val_outline'],
        'high_rar_outline': cached['high_rar_outline'],
        'big_outline': cached['big_outline'],
        'single_values': list(cached['single_values']),
        'top_rar_values': set(cached['top_rar_values']),
        'top_rar_quality_shown': cached['top_rar_quality_shown'],
        'top_val_qual': cached['top_val_qual'],
        'top_val_qual_solid': cached['top_val_qual_solid'],
        'top_val_qual_cat': cached['top_val_qual_cat'],
        'z_count': cached['z_count'],
        's_count': cached['s_count'],
        's_cells': cached['s_cells'],
        'low_cells': dict(cached['low_cells']),
    }


def score_clue(text, agent_mode='general', ctx=None):
    '''动态上下文线索评分：结合当前棋盘揭示度、已有线索与剩余不确定性评估边际信息增益'''

    norm = normalize_clue_text(text)
    if not norm:
        return (0, '空')
    ctx = ctx or {}
    counts = ctx.get('counts') or {}
    facts = ctx.get('facts') or {}
    unk = ctx.get('unknown_cells', 60)
    known_pct = ctx.get('known_pct', 50)
    eff_r = ctx.get('eff_round', 1)
    high_cnt = counts.get('S', 0) + counts.get('Z', 0) + counts.get('U', 0)
    r_counts = facts.get('rarity_count') or {}
    r_cells = facts.get('rarity_cells') or {}
    if facts.get('all_cell_avg') is not None:
        if _is_all_cell_avg_clue(norm):
            return (0, '每格均价已知')
        return (0, '每格均价已明牌(停买)')
    if _is_all_cell_avg_clue(norm):
        return (115, '全场每格均价(直接锁总值)')
    z_decides_highest = r_counts.get('Z') is not None
    if ('最高品质为' in norm or '最高品质' in norm and '轮廓' not in norm and '完整' not in norm and '占格' not in norm) and (facts.get('max_rarity') is not None or z_decides_highest or counts.get('Z', 0) > 0):
        return (0, '最高品质已知')
    if 'Z级' in norm and '数量' in norm and r_counts.get('Z') is not None:
        return (0, 'Z数已知')
    if 'S级' in norm and '数量' in norm and r_counts.get('S') is not None:
        return (0, 'S数已知')
    if 'S级' in norm and '占格' in norm and r_cells.get('S') is not None:
        return (0, 'S格已知')
    if agent_mode == 'nangong_yu' and _RE_NANGONG_OUTLINE.search(norm):
        return (0, '南宫羽首轮已显轮廓')
    if agent_mode == 'miyabi' and ('B级' in norm or 'C级' in norm or ('A级' in norm and eff_r >= 2)):
        return (0, '低级(雅自带)')
    score = 0.0
    reasons = []
    m = _RE_COUNT_N.search(norm)
    n = int(m.group(1)) if m else 1
    k = n ** 0.65
    if '完整信息' in norm:
        mult = 1.25 if high_cnt >= 3 else 1.05 if high_cnt >= 1 or unk >= 35 else 0.75
        if '全部' in norm or '所有' in norm or '选择' in norm:
            score += 92 * mult
            reasons.append('整类明牌')
        elif '最高' in norm or '占格最多' in norm:
            score += 88 * mult
            reasons.append('顶品明牌')
        else:
            score += 56 * k * mult
            reasons.append(f'完整x{n}')
    if '品质' in norm and '完整信息' not in norm:
        if '最高' in norm and '占格' in norm:
            score += 68
            reasons.append('最高品占格')
        elif '最高' in norm and '轮廓' in norm:
            z_unc = counts.get('Z', 0) == 0 and r_counts.get('Z') is None
            score += 76 if z_unc else 48
            reasons.append('最高品轮廓')
        elif '最高' in norm or '全部' in norm:
            z_uncertain = counts.get('Z', 0) == 0 and r_counts.get('Z') is None and unk >= 8
            base = 92 if agent_mode == 'miyabi' and z_uncertain else 78 if z_uncertain else 42
            score += base
            reasons.append('高价值品质')
        else:
            if agent_mode == 'miyabi' and eff_r >= 3 and (known_pct >= 85 or unk <= 20) and counts.get('U', 0) == 0:
                mult = 0.28
            elif known_pct >= 88:
                mult = 0.45
            else:
                mult = 1.0
            score += 45 * k * mult
            reasons.append(f'品质x{n}')
    if '最高价值' in norm and '轮廓' in norm and '品质' not in norm:
        score += 82 if '品类' in norm else 74
        reasons.append('最高价轮廓')
    elif '最高价值' in norm and '占格' in norm:
        score += 72
        reasons.append('最高价占格')
    elif '最高价值' in norm and '品类' in norm and '品质' not in norm and '完整' not in norm:
        score += 36
        reasons.append('最高价品类')
    if 'Z级' in norm:
        mult = 0.45 if unk < 8 and counts.get('Z', 0) == 0 and counts.get('U', 0) == 0 else 1.0
        score += (88 if agent_mode == 'miyabi' else 72) * mult
        reasons.append('Z级信息')
    elif 'S级' in norm:
        if ('平均' in norm or '总价值' in norm) and counts.get('S', 0) >= 3:
            score += 88
            reasons.append(f'S价值(已有{counts.get('S', 0)}S)')
        else:
            score += 65 if agent_mode == 'miyabi' else 52
            reasons.append('S级信息')
    elif 'A级' in norm:
        score += 4 if agent_mode == 'miyabi' else 22
        reasons.append('A级信息')
    elif 'B级' in norm or 'C级' in norm:
        score += 12
        reasons.append('低级统计')
    if ('总价值' in norm or '平均' in norm or '均价' in norm or '价值为' in norm) and 'S级' not in norm and 'Z级' not in norm:
        m_sz = _RE_SIZE_K.search(norm)
        if _is_all_cell_avg_clue(norm):
            score += 115
            reasons.append('全场每格均价')
        elif m_sz:
            kc = int(m_sz.group(1))
            score += 58 if kc >= 4 else 34
            reasons.append(f'{kc}格均价')
        elif '收藏纪念' in norm or '音像文件' in norm or '战术装备' in norm:
            score += 52
            reasons.append('高价类统计')
        else:
            score += 36
            reasons.append('品类统计')
    if '所有藏品的总数量' in norm:
        base = 6 if known_pct >= 85 else 24
        score += base
        reasons.append('全盒总件数')
    m_cat_out = _RE_CAT_OUTLINE.search(norm)
    if '所有藏品的轮廓' in norm or '全部藏品的轮廓' in norm:
        base = 8 if known_pct >= 82 else 55 if unk >= 50 else 35
        score += base
        reasons.append('全轮廓')
    elif m_cat_out:
        hi_cat = m_cat_out.group(1) in ('收藏纪念', '音像文件', '战术装备', '珠宝饰品')
        base = 6 if known_pct >= 86 else (34 if hi_cat else 22) if unk >= 35 else 16
        score += base
        reasons.append(f'{m_cat_out.group(1)[:2]}整类轮廓')
    elif '轮廓' in norm and '最高' not in norm:
        mult = 0.15 if known_pct >= 82 else 1.0
        score += 11 * k * mult
        reasons.append(f'轮廓x{n}')
    if '品类' in norm and '完整信息' not in norm and not m_cat_out:
        mult = 0.35 if known_pct >= 85 else 1.0
        score += 10 * k * mult
        reasons.append(f'品类x{n}')
    if agent_mode == 'nangong_yu':
        if ('总价值' in norm or '平均' in norm or '均价' in norm) and ('收藏纪念' in norm or '珠宝饰品' in norm):
            score += 28
            reasons.append('南宫羽贵重锁值')
        elif '品质' in norm and '完整信息' not in norm and counts.get('U', 0) >= 2:
            score *= 1.30
            reasons.append('南宫羽补品质')
        elif '轮廓' in norm and '品质' not in norm and '完整信息' not in norm and '最高' not in norm:
            score *= 0.70
    elif agent_mode == 'wanzhou':
        if (
            (('总价值' in norm or '平均' in norm or '均价' in norm) and ('S级' in norm or 'Z级' in norm or '收藏纪念' in norm or '占格恰好为' in norm))
            or '完整信息' in norm
        ):
            score += 18
            reasons.append('挽昼高阶锁值')
    return round(score, 1), '+'.join(reasons) or '一般'
