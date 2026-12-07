"""The same decision functions are used in training and in the floating window."""

from pathlib import Path
import json
import math

ROOM_STEPS = {0: 20000, 50000: 250000, 100000: 500000}


def price_grid(final, entry):
    step = final.get('step') or ROOM_STEPS.get(entry, 500000)
    anchor = final.get('highest') or final.get('preview')
    opening = (anchor - 1) % step + 1 if anchor else {20000: 20000, 250000: 250000, 500000: 100000}[step]
    return opening, step


def willingness(params, value, uncertainty, advantage):
    return value * (params['base'] - params['risk'] * uncertainty + params['edge'] * advantage)


def info_limit(params, value, uncertainty, reveal):
    return params['info'] * value * uncertainty * reveal


def uncertainty_of(values, reference, estimate, exact):
    if exact:
        return 0.0
    if len(values) >= 4 and max(values) > min(values):
        v = sorted(values)
        lo = v[len(v) // 4]
        hi = v[len(v) * 3 // 4]
        return min(1.0, max(0.04, (hi - lo) / max(1, estimate)))
    if reference and reference[1] > reference[0]:
        return min(1.0, max(0.08, (reference[1] - reference[0]) / (2 * max(1, estimate))))
    return 0.45


def reveal_fraction(text):
    import re

    n = re.search(r'(\d+)件', text)
    coverage = min(0.6, 0.09 * (int(n[1]) if n else 3))
    if '完整信息' in text:
        return coverage
    if '最高价值' in text or '总价值' in text:
        return 0.45
    if '平均单件' in text or '总数量' in text:
        return 0.3
    return coverage * (0.55 if '品质' in text else 0.3)


class AuctionPolicy:
    def __init__(self, root, entry=50000):
        self.entry = entry
        name = {50000: 'newrich-model.json', 100000: 'wealthy-model.json'}[entry]
        data = json.loads((Path(root) / name).read_text(encoding='utf8'))
        self.params = data['parameters']
        self.version = data['version']

    def decide(self, base, public, uncertainty, final, wallet, factor=1.0, limits=None, entry=50000, params=None):
        fair = round(base * factor / 50) * 50
        if limits:
            fair = max(limits[0], min(limits[1], fair))
        edge = max(-0.5, min(0.5, (fair - public) / max(1, fair))) if public else 0.0
        cap = willingness(params or self.params, fair, uncertainty, edge) if entry == self.entry else fair
        if wallet is not None:
            cap = min(wallet, cap)
        start, step = price_grid(final, entry)
        limit = start + math.floor((cap - start) / step) * step if cap >= start else 0
        top = final.get('highest')
        next_bid = None if top is None else (start if top < start else start + ((top - start) // step + 1) * step)
        act = (
            next_bid is not None
            and next_bid <= limit
            and not final.get('leading')
            and (final.get('left') or 0) > 0
            and (final.get('seconds') or 0) > 0
            and wallet is not None
        )
        return dict(fair=fair, cap=limit, next=next_bid, bid=act, edge=edge)
