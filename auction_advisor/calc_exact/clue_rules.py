from dataclasses import dataclass
from functools import lru_cache
import re

CATEGORIES = ('战术装备', '工业物资', '珠宝饰品', '音像文件', '收藏纪念', '日用服饰')
GRADES = 'CBASZ'


def names_red_grade(text):
    text = ''.join(text.upper().split())
    return 'Z级' in text or 'Z品质' in text or '品质为Z' in text


@dataclass(frozen=True)
class Rule:
    scope: str
    select: str
    take: int
    fields: tuple
    measure: str
    categories: int = 0


def prefers_unmarked(effect):
    return bool(effect.take and effect.fields and effect.fields != ('q',))


@lru_cache(maxsize=16384)
def reveals_more(a, b):
    if a == b or a.measure or b.measure or not a.fields or not b.fields:
        return False
    if (a.scope, a.select, a.categories) != (b.scope, b.select, b.categories):
        return False
    if a.take and prefers_unmarked(a) != prefers_unmarked(b):
        return False
    return (not a.take or 0 < b.take <= a.take) and set(a.fields).issuperset(b.fields)


def personal_price(offers):
    prices = {
        o['cost']
        for o in offers
        if o.get('cost') is not None
        and not o.get('obtained')
        and not o.get('locked')
        and not o.get('won')
    }
    return next(iter(prices)) if len(prices) == 1 else None


def personal_exhausted(offers):
    obtained = sum(bool(o.get('obtained')) for o in offers)
    limits = [o['purchase_limit'] for o in offers if o.get('purchase_limit')]
    if limits and obtained >= min(limits):
        return True
    if any(o.get('remaining_purchases') is not None for o in offers):
        return all((o.get('remaining_purchases') or 0) == 0 for o in offers)
    return obtained > 0 and not any(o.get('buy_enabled') and not o.get('obtained') for o in offers)


@lru_cache(maxsize=1024)
def rule(text):
    text = text.replace('服饰日用', '日用服饰')
    cat = next((c for c in CATEGORIES if c in text), '')
    q = re.search(r'([CBASZ])级', text)
    size = re.search(r'恰好为(\d+)格', text)
    scope = cat or (q[1] if q else (size[1] + '格' if size else '全部'))
    select = next((word for word in ('最高品质', '最高价值', '占格最多') if word in text), '')
    n = re.search(r'随机(?:显示)?(\d+)件', text)
    measure = next(
        (
            key
            for word, key in (
                ('本场藏品的最高品质', '最高品质'),
                ('平均单件', '单件均价'),
                ('每格的均价', '每格均价'),
                ('总占格数', '占格'),
                ('总数量', '件数'),
                ('总价值', '总价'),
                ('藏品的占格数为', '单件占格'),
                ('藏品的价值为', '单价'),
            )
            if word in text
        ),
        '',
    )
    tail = text.rsplit('藏品', 1)[-1]
    fields = tuple(key for word, key in (('轮廓', 'shape'), ('品质', 'q'), ('品类', 'cat')) if word in tail)
    if '完整信息' in tail:
        fields = ('shape', 'q', 'cat', 'id')
    cats = (2 if '{1}' in text else 1) if '品类下全部藏品' in text else 0
    if not measure and not fields:
        raise ValueError('线索效果未定义 ' + text)
    return Rule(scope, select, int(n[1]) if n else 0, fields, measure, cats)


def novelty(text, marks, stats):
    r = rule(text)
    if r.measure:
        if any(s['scope'] == r.scope and s['kind'] == r.measure and 'upper' not in s for s in stats):
            return 0.0
        complement = any(s['scope'] == r.scope and s['kind'] in ('件数', '单件均价', '总价') for s in stats)
        return min(0.9, (0.6 if r.scope == '全部' else 0.35) + (0.22 if complement else 0))
    relevant = [m for m in marks if r.scope == '全部' or r.scope in (m.get('cat'), m.get('q'))]
    weighted = 0.0
    for k, w in (('id', 0.5), ('q', 0.29), ('shape', 0.16), ('cat', 0.08)):
        if k not in r.fields:
            continue
        observed = sum(bool(m.get('w' if k == 'shape' else k)) for m in relevant)
        weighted += w * (1 - observed / (len(relevant) + 2))
    reach = min(1.0, r.take / 6) if r.take else 0.85
    if r.select:
        reach = max(reach, 0.8 if r.select == '最高价值' else 0.55)
    return min(1.0, weighted * reach)
