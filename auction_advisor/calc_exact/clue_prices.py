"""Price public listings from paired training returns and the player's visible facts."""

from .auction_policy import price_grid
from .clue_rules import GRADES, rule, reveals_more
from .clue_context import known_state, price_card, role_covers, solved_value


def covered(effect, marks, facts):
    group = facts.get(effect.scope, {})
    count = group.get('件数')
    if count == 0:
        return True
    highest = facts.get('全部', {}).get('最高品质')
    if highest is not None and effect.scope in tuple(GRADES) and GRADES.index(effect.scope) > highest:
        return True
    if effect.measure and not effect.take:
        if effect.measure in group:
            return True
        if effect.measure == '最高品质' and (
            facts.get('Z', {}).get('件数', 0) > 0 or any(m.get('q') == 'Z' for m in marks)
        ):
            return True
        if effect.measure == '总价' and count is not None and '单件均价' in group:
            return True
        if effect.measure == '总价' and group.get('占格') is not None and '每格均价' in group:
            return True
        if effect.measure == '单件均价' and count and '总价' in group:
            return True
        if effect.measure == '每格均价' and group.get('占格') and '总价' in group:
            return True
    if count is None:
        return False
    visible = [
        m
        for m in marks
        if effect.scope == '全部'
        or effect.scope in (m.get('q'), m.get('cat'))
        or (m.get('w', 0) and m.get('h', 0) and effect.scope == f"{m['w'] * m['h']}格")
    ]
    if len(visible) != count:
        return False
    if all(m.get('id') for m in visible):
        return True
    if effect.measure or effect.select or effect.categories:
        return False
    return all(
        all((m.get('w') and m.get('h')) if field == 'shape' else m.get(field) for field in effect.fields)
        for m in visible
    )


def quote_offers(table, entry, offers, clues, stats, marks, wallet, skill, limits, seen=(), *, context_turn=None):
    stats = list(stats)
    context = known_state(stats, marks) if context_turn is not None else None
    facts = {}
    for s in stats:
        if 'upper' not in s:
            facts.setdefault(s['scope'], {})[s['kind']] = float(s['value'])
    identified = sum(bool(m.get('id')) for m in marks)
    mix = min(8, identified) / 8
    whole = facts.get('全部', {})
    solved = (
        (limits and limits[0] == limits[1])
        or solved_value(facts)
        or ('件数' in whole and identified == whole['件数'])
    )
    available = None if wallet is None else max(0, wallet - price_grid({}, entry)[0])
    rows = []
    for o in offers:
        if o.get('won') or o.get('locked') or o.get('obtained'):
            continue
        cid = o.get('id')
        price = o.get('cost')
        who = o.get('who', 0)
        row = dict(
            slot=o['slot'],
            clue=cid,
            next=price,
            cap=None,
            status='待识别',
            bidders=len(set(o.get('bidders') or []) - {0, 1}),
        )
        rows.append(row)
        if cid not in clues or str(cid) not in table['0-base']:
            if who == 1:
                row['status'] = '领先'
            continue
        effect = rule(clues[cid])
        duplicate = (
            not effect.take and not effect.categories and clues[cid].rstrip('。.') in seen
        ) or covered(effect, marks, facts)
        if context is not None:
            duplicate = duplicate or role_covers(skill, context_turn, effect)
        bonus = skill == 6
        key = str(2002 if duplicate and bonus else cid)
        variant = 'bonus' if bonus and not duplicate else 'base'
        cap = (1 - mix) * table['0-' + variant][key] + mix * table['8-' + variant][key]
        reason = ''
        if solved or (duplicate and not bonus):
            cap = 0
            reason = '总值已知' if solved else '已知'
        elif duplicate:
            reason = '仅计技能'
        if context is not None:
            reduction = 0
            if not solved and (not duplicate or bonus):
                cap, reduction, reason = price_card(
                    entry,
                    skill,
                    context_turn,
                    None if duplicate else cid,
                    effect,
                    context,
                    facts,
                    bonus=bonus,
                )
            row['error_reduction'] = reduction
        if limits and limits[1] >= limits[0]:
            cap = min(cap, limits[1] - limits[0])
        cap = int(cap // 100) * 100
        valuation = cap
        if available is not None:
            cap = min(cap, available)
        row.update(cap=cap, reason=reason)
        if who == 1:
            row['status'] = '领先'
        elif cap == 0:
            row['status'] = '跳过'
        elif price is None or price <= 0 or (who and o.get('bid') is not None and price <= o['bid']):
            row['status'] = '等报价'
        elif price > cap:
            row['status'] = '停手'
        elif wallet is None:
            row['status'] = '等余额'
        else:
            row['status'] = '可竞价'
        evaluated_price = o.get('bid') if who == 1 else price
        if evaluated_price is not None and evaluated_price > 0 and row['status'] != '等报价':
            row['net'] = valuation - evaluated_price
    if context is not None:
        eligible = [
            r
            for r in rows
            if r.get('reason') not in ('已知', '总值已知', '仅计额外揭示')
            and r.get('error_reduction') is not None
            and r['next'] is not None
            and r['status'] in ('可竞价', '停手', '跳过')
        ]
        for row in eligible:
            effect = rule(clues[row['clue']])
            for other in eligible:
                if reveals_more(effect, rule(clues[other['clue']])):
                    row['error_reduction'] = max(row['error_reduction'], other['error_reduction'])
                    row['cap'] = max(row['cap'], other['cap'])
                    row['net'] = max(
                        row.get('net', -row['next']),
                        other.get('net', 0) + other['next'] - row['next'],
                    )
            if row['cap'] > 0 and 0 < row['next'] <= row['cap'] and wallet is not None:
                row['status'] = '可竞价'
    return rows


def public_order(rows):
    def priority(row):
        status = row['status']
        margin = row['cap'] - row['next'] if status == '可竞价' else row.get('net')
        return (status == '领先', status == '可竞价', margin is not None, margin or 0)

    return sorted(rows, key=priority, reverse=True)


def render_quotes(rows):
    if not rows:
        return '本轮线索已成交或待上架'
    lead = next((r for r in rows if r['status'] == '领先'), None)
    choices = [r for r in rows if r['status'] == '可竞价']
    if lead:
        heading = f"保持 {lead['slot']} 号领先"
    elif choices:
        best = public_order(choices)[0]
        heading = f"竞 {best['slot']} 号 · 出 {best['next']:,} 币"
    elif any(r['status'].startswith(('等', '待')) for r in rows):
        heading = '等待读数'
    else:
        heading = '本轮停手'
    lines = [heading]
    for row in rows:
        status = row['status']
        cap = row['cap']
        price = row['next']
        if cap is not None:
            status = (f'下一价 {price:,}' if price is not None else '下一价待识别') + f' ／ 上限 {cap:,}'
            detail = row.get('reason') or ('多人竞价' if row['bidders'] >= 2 else '')
            if row['status'] in ('停手', '领先', '等余额', '跳过', '等报价'):
                detail = '·'.join(filter(None, (row['status'], detail)))
            if detail:
                status += ' · ' + detail
        lines.append(f"{row['slot']}号\u3000{status}")
    return '\n'.join(lines)
