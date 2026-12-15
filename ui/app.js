/* ============================================================
   拍卖估值助手 · 前端主逻辑
   - 桌面模式通过 pywebview 接收识别数据，浏览器模式使用演示数据
   ============================================================ */
(() => {
'use strict';

const params = new URLSearchParams(location.search);
const DEMO = params.has('demo') || !(window.chrome?.webview || window.pywebview);
let api = null;

/* ------------------------------------------------------------ 状态 */
const S = {
  ready: null,
  upd: null,
  history: [],
  details: {},
  detailId: null,
  lastViewedId: null,
  historyPosition: null,
  view: 'hud',
  theme: params.get('theme') || localStorage.getItem('zzz-theme') || 'light',
  paused: false,
  overlayOn: true,
  takeoverOn: false,
  takeoverRevision: -1,
  takeoverFinalBidSeconds: 5,
  pinOn: true,
  keepZ: false,
  keepS: false,
  strategyId: '1207',
  connected: false,
  error: '',
  cfg: {
    ocr_device: 'cpu',
    risk_mode: 'conservative',
  },
  demoScene: params.get('scene') || 'final_go',
};

/* ------------------------------------------------------------ 工具 */
const $ = s => document.querySelector(s);
const fmtW = (v, d = 1) => v == null ? '—' : (v / 10000).toFixed(d) + '万';
const fmtN = v => v == null ? '—' : Number(v).toLocaleString('en-US');
const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const AGENTS = {
  miyabi: '星见雅', nangong_yu: '南宫羽', wanzhou: '挽昼',
  remiel: '蕾米埃尔', kafka: '卡芙卡', ellen: '艾莲',
  ye_shunguang: '叶瞬光', nicole: '妮可', vivian: '薇薇安',
  pelois: '佩洛伊斯', severian: '赛维里安', fioni: '菲欧妮',
};
const TIER_NAMES = { mid: '新贵场', vip: '富豪场', low: '入门场' };

/* 引擎状态色 → 语义色调（沿用原 Tk UI 的 _map_status 分组） */
function toneOf(color) {
  const c = String(color || '').toLowerCase();
  if (['#55ff88', '#66ff99', '#4ade80', '#7ef29d'].includes(c)) return 'go';
  if (['#ff5555', '#ff6666', '#ff7777', '#f87171'].includes(c)) return 'stop';
  if (['#ffd966', '#ffcc00', '#ffb86c', '#ffaa44'].includes(c)) return 'warn';
  if (['#66d9ef', '#5ce1e6', '#9cdcfe'].includes(c)) return 'info';
  return 'idle';
}
const BADGE = { go: '建议执行', stop: '建议停手', warn: '流程提示', info: '实时识别', idle: '等待画面' };

function clueTag(t) {
  if (t.startsWith('公共线索')) return ['pub', '公共'];
  if (t.startsWith('竞拍线索')) return ['bid', '竞拍'];
  if (t.startsWith('个人线索')) return ['per', '个人'];
  return ['', '线索'];
}

/* ------------------------------------------------------------ 棋盘渲染 */
function boardCell() {
  const wrap = $('#dBoard').parentElement;
  const w = (wrap ? wrap.clientWidth : 360) - 26;
  return Math.max(22, Math.min(40, Math.floor(w / 12)));
}

function renderBoard(el, board) {
  const cell = boardCell();
  el.style.setProperty('--cell', cell + 'px');
  let html = '<div class="cellbg">' + '<i></i>'.repeat(120) + '</div>';
  if (!board || !board.items || !board.items.length) {
    el.innerHTML = html + '<div class="board-empty">该局无棋盘记录</div>';
    return;
  }
  for (const it of board.items) {
    const x = it.c * cell, y = it.r * cell, w = it.w * cell, h = it.h * cell;
    const rar = it.rarity && it.rarity !== 'U' ? it.rarity : 'U';
    const cls = ['it', 'r' + rar];
    if (it.dashed) cls.push('dash');
    if (it.full_info) cls.push('exact');
    const parts = [`<div class="rr">${rar === 'U' ? '?' : rar}${it.dashed ? ' ?' : ''}</div>`];
    if (it.w >= 2 && it.exact_value) {
      parts.push(`<div class="vv">${fmtW(it.exact_value, it.exact_value >= 1000000 ? 0 : 1)}</div>`);
    } else if (it.w >= 2 && it.h >= 2 && it.category) {
      parts.push(`<div class="cc">${esc(it.category)}</div>`);
    }
    const tip = [
      `品质 ${rar === 'U' ? '未知' : rar} · 占格 ${it.w}×${it.h}（${it.cells} 格）`,
      it.category ? `品类 ${it.category}` : '品类 未知',
      it.exact_value ? `图鉴价 ${fmtN(it.exact_value)}${it.exact_idx != null ? ` · 编号 ${it.exact_idx}` : ''}` : null,
      it.dashed ? `暗格 · 可行形状 ${it.feasible_shapes ? it.feasible_shapes.length : 1} 种` : null,
    ].filter(Boolean).join('\n');
    html += `<div class="${cls.join(' ')}" style="left:${x + 2}px;top:${y + 2}px;width:${w - 4}px;height:${h - 4}px" title="${esc(tip)}">${parts.join('')}</div>`;
  }
  el.innerHTML = html;
}

/* ------------------------------------------------------------ HUD 渲染 */
function renderHud() {
  const u = S.upd;
  const tone = u ? toneOf(u.color) : 'idle';
  const ev = u ? u.ev : null;

  const advice = $('#advice');
  advice.style.setProperty('--tone', `var(--${tone})`);
  advice.style.setProperty('--tone-soft', `var(--${tone}-soft)`);

  const badge = $('#badge');
  badge.className = 'pill ' + tone;
  badge.textContent = BADGE[tone];
  $('#headline').textContent = u ? u.head : (S.connected ? '等待拍卖大厅' : '启动中…');
  $('#detail').textContent = u ? (u.detail || '') : (S.connected ? '引擎已就绪，等待识别' : '正在连接识别引擎');
  $('#stageTag').textContent = u
    ? [AGENTS[u.agent_mode], u.round ? `第 ${u.round} 轮` : null, u.stage].filter(Boolean).join(' · ') || '—'
    : '—';

  /* 出价上限 */
  const capV = ev ? (ev.max_bid || 0) : 0;
  const capEl = $('#capVal');
  const capTone = capV > 0 ? 'go' : (ev ? 'stop' : 'idle');
  $('#mCap').style.setProperty('--tone', `var(--${capTone})`);
  $('#mCap').style.setProperty('--tone-soft', `var(--${capTone}-soft)`);
  if (!ev) {
    capEl.className = 'val num na'; capEl.textContent = '— 待进局 —';
    $('#capSub').textContent = '进入对局后实时计算';
    $('#capBar').style.width = '0%';
  } else if (capV > 0) {
    capEl.className = 'val num'; capEl.style.color = 'var(--go)';
    capEl.innerHTML = `${(capV / 10000).toFixed(1)}<small>万</small>`;
    $('#capSub').innerHTML = `策略 <b style="color:var(--tx2)">${esc(riskName(S.cfg.risk_mode))}</b> · 超线停手`;
    $('#capBar').style.width = Math.min(100, capV / (ev.ev_total || 1) * 100) + '%';
    $('#capBar').style.background = 'var(--go)';
  } else {
    capEl.className = 'val num'; capEl.style.color = 'var(--stop)';
    capEl.innerHTML = `0<small>不跟</small>`;
    $('#capSub').textContent = '已超上限，建议停手';
    $('#capBar').style.width = '0%';
  }
  $('#capRisk').textContent = riskName(S.cfg.risk_mode);

  /* 全盘估值 */
  const evEl = $('#evVal');
  if (ev) {
    evEl.className = 'val num'; evEl.style.color = '';
    evEl.innerHTML = `${(ev.ev_total / 10000).toFixed(1)}<small>万</small>`;
    $('#evSub').innerHTML = `保底 P15 <b class="num" style="color:var(--tx2)">${fmtW(ev.p15, 0)}</b>`;
    $('#evKnown').textContent = `揭示 ${ev.known_pct}%`;
    $('#evBar').style.width = ev.known_pct + '%';
    $('#evBar').style.background = 'var(--info)';
  } else {
    evEl.className = 'val num na'; evEl.textContent = '— 待进局 —';
    $('#evSub').textContent = '保底 P15: —';
    $('#evKnown').textContent = '揭示 —';
    $('#evBar').style.width = '0%';
  }

  /* 估值构成 */
  if (ev) {
    $('#evRev').textContent = fmtW(ev.ev_revealed);
    $('#evUnk').textContent = fmtW(ev.ev_unknown);
    $('#evStd').textContent = fmtW(ev.box_std);
    const max = Math.max(ev.ev_total, ev.max_bid || 0, ev.p15 || 0) * 1.08;
    $('#segRev').style.width = (ev.ev_revealed / max * 100) + '%';
    $('#segUnk').style.width = (ev.ev_unknown / max * 100) + '%';
    const mk = (cls, label, val) => {
      const pct = Math.max(0, Math.min(100, val / max * 100));
      const align = pct > 78 ? 'right:0;align-items:flex-end'
        : pct < 22 ? 'left:0;align-items:flex-start'
        : `left:${pct}%;transform:translateX(-50%)`;
      return `<div class="mark ${cls}" style="${align}"><span class="tick"></span><span class="txt">${label} ${fmtW(val, 0)}</span></div>`;
    };
    $('#marks').innerHTML = mk('cap', '上限', ev.max_bid || 0) + mk('p15', 'P15', ev.p15 || 0);
    $('#rarRow').innerHTML = ['Z', 'S', 'A', 'B', 'C']
      .filter(r => ev.counts && ev.counts[r])
      .map(r => `<span class="r"><i style="background:var(--r${r})"></i>${r}<b>${ev.counts[r]}</b>件</span>`)
      .join('');
  } else {
    $('#evRev').textContent = $('#evUnk').textContent = $('#evStd').textContent = '—';
    $('#segRev').style.width = '0%'; $('#segUnk').style.width = '0%';
    $('#marks').innerHTML = ''; $('#rarRow').innerHTML = '';
  }

  /* 线索 */
  const list = [];
  if (ev && ev.clue_impacts) ev.clue_impacts.forEach(t => list.push(['imp', '影响', t]));
  ((u && u.text_clues) || []).slice().reverse().forEach(t => {
    const [c, n] = clueTag(t); list.push([c, n, t]);
  });
  const card = $('#clueCard');
  if (list.length) {
    card.style.display = '';
    $('#clueCount').textContent = `${list.length} 条`;
    $('#clueList').innerHTML = list.map(([c, n, t]) => {
      const body = esc(t).replace(/([\d,]{3,})/g, '<b>$1</b>');
      return `<div class="clue"><span class="t ${c}">${n}</span><span class="x">${body}</span></div>`;
    }).join('');
  } else {
    card.style.display = 'none';
  }

  /* 状态栏 */
  $('#sbMs').textContent = u && u.frame_ms ? u.frame_ms + 'ms' : '—';
  $('#sbBackend').textContent = u && u.backend ? u.backend : '—';
  $('#sbLog').textContent = u && u.logged ? u.logged : '待机';
  $('#sbSaved').style.display = u && u.settle_saved ? '' : 'none';

  /* 顶部提示条 */
  const banner = $('#banner');
  if (S.error) {
    banner.className = 'banner on';
    $('#bannerText').innerHTML = `<b>识别引擎异常：</b>${esc(S.error)}`;
  } else if (!S.connected && !DEMO) {
    banner.className = 'banner warn on';
    $('#bannerText').innerHTML = '<b>未连接到识别引擎</b>，请查看启动窗口中的日志';
  } else {
    banner.className = 'banner';
  }

  const rs = $('#runstate');
  rs.classList.toggle('paused', S.paused);
  rs.classList.toggle('dead', !S.connected && !DEMO);
  $('#runtext').textContent = !S.connected && !DEMO ? '未连接' : (S.paused ? '已暂停' : '运行中');
}

function riskName(k) {
  const r = (S.ready && S.ready.risk || []).find(x => x.k === k);
  return r ? r.name : k;
}

/* ------------------------------------------------------------ 战绩渲染 */
function renderStats() {
  const recs = S.history;
  if (!recs.length) {
    $('#kpis').innerHTML = '<div class="card kpi"><div class="lab">暂无对局记录</div><div class="sub">完成一局后自动汇总</div></div>';
    $('#pnlBars').innerHTML = '<div class="mini-note">暂无数据</div>';
    $('#splitBox').innerHTML = '<div class="mini-note">暂无数据</div>';
    $('#hist').innerHTML = '<div class="mini-note">暂无对局记录</div>';
    $('#histCount').textContent = '0 局';
    renderDetail();
    return;
  }
  const pnl = r => r.my_pnl / 10000;
  const total = recs.reduce((a, r) => a + pnl(r), 0);
  const rebate = recs.reduce((a, r) => a + r.rebate / 10000, 0);
  const won = recs.filter(r => r.won);
  const wonPos = won.filter(r => r.my_pnl > 0).length;
  const wonNet = won.reduce((a, r) => a + pnl(r), 0);
  const dodged = recs.filter(r => !r.won && r.wcost > r.box);
  const bleed = dodged.reduce((a, r) => a + (r.wcost - r.box) / 10000, 0);
  const best = Math.max(...recs.map(pnl));
  const sess = recs.slice(-3);
  const sPnl = sess.reduce((a, r) => a + pnl(r), 0);
  const dur = r => {
    const a = Date.parse(r.start), b = Date.parse(r.ts);
    return (isFinite(a) && isFinite(b)) ? Math.max(90, Math.min(600, (b - a) / 1000)) : 210;
  };
  const hours = (recs.reduce((a, r) => a + dur(r), 0) + 30 * (recs.length - 1)) / 3600;
  const rate = total / hours;
  const r34 = recs.filter(r => r.eff_round >= 3 && r.ev);
  const mae = r34.length ? r34.reduce((a, r) => a + Math.abs(r.ev - r.box), 0) / r34.length / 10000 : 0;

  const kpi = (lab, val, sub, cls = '') =>
    `<div class="card kpi"><div class="lab">${lab}</div><div class="val ${cls}">${val}</div><div class="sub">${sub}</div></div>`;
  $('#kpis').innerHTML =
    kpi('总盈利', `${total >= 0 ? '+' : ''}${total.toFixed(1)}<small>万</small>`, `${recs.length} 局`, total >= 0 ? 'pos' : 'neg') +
    kpi('历史时薪', `${rate >= 0 ? '+' : ''}${rate.toFixed(0)}<small>万/h</small>`, `有效时长 ${hours.toFixed(2)} h`) +
    kpi('本次（近 3 局）', `${sPnl >= 0 ? '+' : ''}${sPnl.toFixed(1)}<small>万</small>`, `上局 ${pnl(recs[recs.length - 1]).toFixed(1)} 万`, sPnl >= 0 ? 'pos' : 'neg') +
    kpi('最高单局', `+${best.toFixed(1)}<small>万</small>`, `R3+ 估差 MAE ${mae.toFixed(1)} 万`);

  const recent = recs.slice(-7);
  const maxAbs = Math.max(...recent.map(r => Math.abs(pnl(r)))) || 1;
  $('#pnlBars').innerHTML = recent.map(r => {
    const v = pnl(r), h = Math.max(3, Math.abs(v) / maxAbs * 38);
    const bar = `<span class="col ${v < 0 ? 'neg' : ''}" style="height:${h}px"></span>`;
    const val = `<span class="vl">${v >= 0 ? '+' : ''}${v.toFixed(1)}</span>`;
    return `<div class="b"><div class="plot">
        <div class="up">${v >= 0 ? val + bar : ''}</div>
        <div class="dn">${v < 0 ? bar + val : ''}</div>
      </div><span class="lb">${(r.ts || '').slice(11, 16)}</span></div>`;
  }).join('');

  const row = (nm, val, max, cls = '') => `<div class="split-row"><span class="nm">${nm}</span>
    <span class="tr"><i class="${cls}" style="width:${Math.min(100, Math.abs(val) / max * 100)}%"></i></span>
    <span class="vl">${val >= 0 ? '+' : ''}${val.toFixed(1)}万</span></div>`;
  const mx = Math.max(Math.abs(total), rebate, bleed, 1);
  $('#splitBox').innerHTML =
    row('白嫖对手分红', rebate, mx) +
    row('中标净盈', wonNet, mx, wonNet < 0 ? 'neg' : '') +
    row('对手扛下溢价', bleed, mx, 'warn') +
    `<div class="mini-note" style="margin-top:9px">
      中标 <b>${won.length}</b> 局（${wonPos} 局盈利 · 胜率 ${won.length ? (wonPos / won.length * 100).toFixed(0) : 0}%）<br>
      停手躲开毒盒 <b>${dodged.length}</b> 次 · 对手替你扛下溢价亏损 <b>${bleed.toFixed(1)}万</b>
    </div>`;

  $('#histCount').textContent = `${recs.length} 局 · 点击看详情`;
  $('#hist').innerHTML = recs.slice().reverse().map(r => {
    const v = pnl(r);
    return `<button class="hrow${r.id === S.lastViewedId ? ' last-viewed' : ''}" data-mid="${esc(r.id)}">
      <div class="l1">
        <span class="ts">${esc((r.ts || '').slice(5, 16).replace('T', ' '))}</span>
        ${r.won ? '<span class="pill go">中标</span>' : '<span class="pill idle">未中标</span>'}
        <span class="spacer"></span>
        <span class="pn ${v >= 0 ? 'pos' : 'neg'}">${v >= 0 ? '+' : ''}${v.toFixed(1)}万</span>
        <svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>
      </div>
      <div class="l2">
        <span>估值 <b>${fmtW(r.ev)}</b></span>
        <span>上限 <b>${fmtW(r.cap, 0)}</b></span>
        <span>揭示 <b>${r.known}%</b></span>
        <span>花费 <b>${fmtN(r.spent)}</b></span>
        <span>盒子 <b>${fmtW(r.box)}</b></span>
        <span>成交 <b>${fmtW(r.wcost)}</b></span>
      </div>
    </button>`;
  }).join('');

  renderDetail();
}

/* ------------------------------------------------------------ 战绩详情 */
function renderDetail() {
  const listEl = $('#statsList'), detEl = $('#statsDetail');
  const d = S.detailId ? S.details[S.detailId] : null;
  const rec = S.detailId ? S.history.find(r => r.id === S.detailId) : null;
  if (!d || !rec) {
    listEl.style.display = ''; detEl.style.display = 'none';
    return;
  }
  if (listEl.style.display !== 'none' && S.view === 'stats') {
    const content = $('#content');
    const row = $('#hist [data-mid="' + CSS.escape(rec.id) + '"]');
    // 详情打开期间可能新增战绩，优先保留原卡片在视口中的位置。
    S.historyPosition = {
      scrollTop: content.scrollTop,
      offset: row ? row.getBoundingClientRect().top - content.getBoundingClientRect().top : null,
    };
    S.lastViewedId = rec.id;
    $('#hist .last-viewed')?.classList.remove('last-viewed');
    row?.classList.add('last-viewed');
    content.scrollTop = 0;
  }
  listEl.style.display = 'none'; detEl.style.display = '';

  const v = rec.my_pnl / 10000;
  $('#dTime').textContent = (rec.ts || '').slice(0, 16).replace('T', ' ');
  $('#dResult').innerHTML = rec.won
    ? '<span class="pill go">中标</span>' : '<span class="pill idle">未中标</span>';
  const tierName = TIER_NAMES[rec.tier] || (S.ready && S.ready.tier && S.ready.tier.name) || '新贵场';
  $('#dStage').textContent = `${tierName} · ${AGENTS[d.agent_mode] || '星见雅'} · 第 ${d.round || '—'} 轮 · ${d.stage || '—'}`;

  const st = d.settle || {};
  const fact = (l, val, cls = '') => `<div class="fact"><div class="l">${l}</div><div class="v ${cls}">${val}</div></div>`;
  $('#dFacts').innerHTML =
    fact('全盘估值', fmtW(rec.ev)) +
    fact('出价上限', fmtW(rec.cap, 0)) +
    fact('保底 P15', fmtW(rec.p15, 0)) +
    fact('揭示度', `${rec.known}<small>%</small>`) +
    fact('线索花费', fmtN(rec.spent)) +
    fact('盒子价值', fmtW(rec.box)) +
    fact('成交价', fmtW(rec.wcost)) +
    fact('我的盈亏', `${v >= 0 ? '+' : ''}${v.toFixed(1)}<small>万</small>`, v >= 0 ? 'pos' : 'neg');

  renderBoard($('#dBoard'), d.board);
  const items = (d.board && d.board.items) || [];
  const exactN = items.filter(i => i.full_info).length;
  const darkN = items.filter(i => i.dashed).length;
  $('#dBoardMeta').textContent = d.board
    ? `已揭示 ${d.board.revealed_cells} 格 · 未知 ${d.board.unknown_cells} 格 · ${items.length} 件 · 明牌 ${exactN} · 暗格 ${darkN}`
    : '无棋盘记录';

  const settled = d.settled_board;
  $('#dSettledSection').hidden = !settled;
  if (settled) {
    const verified = settled.status === 'complete';
    $('#dSettledBoard').hidden = !verified;
    $('#dSettledMeta').textContent = verified
      ? `${settled.matched_items} 件 · 占 ${settled.occupied_cells} 格 · 合计 ${fmtN(settled.matched_value)} 丁尼 · 悬停看单件`
      : `结算棋盘尚未通过核对 · 已匹配 ${settled.matched_items} 件`;
    if (verified) renderBoard($('#dSettledBoard'), settled);
  }

  const imp = d.clue_impacts || [];
  $('#dImpactCount').textContent = `${imp.length} 条`;
  $('#dImpacts').innerHTML = imp.length
    ? imp.map(t => `<div class="impact"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v18M5 10l7-7 7 7"/></svg><span>${esc(t)}</span></div>`).join('')
    : '<div class="mini-note">本局无线索联合估值影响记录。</div>';

  const tc = d.text_clues || [];
  $('#dClueCount').textContent = `${tc.length} 条`;
  $('#dTextClues').innerHTML = tc.length
    ? tc.map(t => {
      const [c, n] = clueTag(t);
      const body = esc(t).replace(/([\d,]{3,})/g, '<b>$1</b>');
      return `<div class="clue"><span class="t ${c}">${n}</span><span class="x">${body}</span></div>`;
    }).join('')
    : '<div class="mini-note">本局未捕获到线索文本。</div>';

  const rounds = [];
  (d.clues_seen || []).forEach(r => rounds.push({ round: r.round, kind: '买线索', items: r.clues || [] }));
  (d.clue_bids_seen || []).forEach(r => rounds.push({ round: r.round, kind: '竞拍线索', items: r.clues || [] }));
  rounds.sort((a, b) => a.round - b.round || (a.kind === '买线索' ? -1 : 1));
  $('#dRoundCount').textContent = `${rounds.length} 轮`;
  $('#dRounds').innerHTML = rounds.length
    ? rounds.map(r => `
      <div class="round card">
        <div class="card-h">第 ${r.round} 轮 · ${r.kind}<span class="spacer"></span><span class="tag">${r.items.length} 条</span></div>
        <div class="card-b"><div class="clue-list">${r.items.map(t =>
      `<div class="clue"><span class="t ${r.kind === '买线索' ? 'per' : 'bid'}">${r.kind === '买线索' ? '买' : '拍'}</span><span class="x">${esc(t)}</span></div>`).join('')}</div></div>
      </div>`).join('')
    : '<div class="mini-note">本局无买线索 / 竞拍线索题目记录。</div>';

  const notes = (d.notes || []).concat([
    `揭示度 ${rec.known}% · 未知 ${d.unknown_cells ?? '—'} 格（等效 ${d.eff_unknown ?? '—'} 格）`,
    `原始上限 ${fmtW(d.raw_cap)} → 策略上限 ${fmtW(rec.cap, 0)} · 盒子 σ ${fmtW(d.box_std)}`,
    `对手最高出价 ${fmtW(d.max_bid_seen, 0)} · 对手盈亏 ${fmtW(st.winner_pnl)}`,
    `图鉴明牌 ${d.exact_count ?? exactN} 件`,
  ]);
  $('#dNotes').innerHTML = notes.map(n => '· ' + esc(n)).join('<br>');
}

/* ------------------------------------------------------------ 设置渲染 */
function renderSettings() {
  const rd = S.ready;
  const devs = rd && rd.devices && rd.devices.length
    ? rd.devices
    : [{ spec: 'cpu', name: 'CPU 模式', desc: 'ONNX Runtime 多线程', tag: 'Compatible', ready: true }];
  const risks = rd && rd.risk && rd.risk.length
    ? rd.risk
    : [
        { k: 'conservative', name: '稳健', desc: '防亏优先 · 稳健停手' },
        { k: 'neutral', name: '中性', desc: '预估仓位 - 已投资' },
        { k: 'aggressive', name: '激进', desc: '高弹性 · 冲刺抢包' },
      ];
  const strategies = rd && rd.strategies && rd.strategies.length
    ? rd.strategies
    : [{ k: '1207', name: '新贵场-星见雅', desc: '', target_tier: 'mid', tag: '1207.json' }];
  const activeStrategy = strategies.find(st => st.k === S.strategyId) || strategies[0];
  const isVipStrategy = activeStrategy && (activeStrategy.target_tier === 'vip' || String(activeStrategy.name || '').includes('富豪场'));
  const riskDescFor = r => {
    if (r.k === 'conservative') return isVipStrategy ? '富豪 P25 控险 · 防亏优先' : '新贵容亏 15万 · 防亏优先';
    if (r.k === 'neutral') return '预估仓位 - 已投资';
    if (r.k === 'aggressive') return isVipStrategy ? '富豪 P50 抢包 · 高弹性' : '新贵容亏 40~50万 · 冲刺抢包';
    return r.desc || '';
  };

  $('#devList').innerHTML = devs.map(d =>
    `<button class="opt ${d.spec === S.cfg.ocr_device ? 'on' : ''}" data-dev="${esc(d.spec)}">
      <span class="rd"></span><span class="tx"><b>${esc(d.name)}</b><span>${esc(d.desc || '')}${d.ready === false ? ' · 未就绪' : ''}</span></span>
      <span class="tagx">${esc(d.tag || '')}</span></button>`).join('');
  $('#riskList').innerHTML = risks.map(r =>
    `<button class="opt ${r.k === S.cfg.risk_mode ? 'on' : ''}" data-risk="${esc(r.k)}" title="${esc(r.menu || riskDescFor(r))}">
      <span class="tx"><b>${esc(r.name)}</b><span>${esc(riskDescFor(r))}</span></span></button>`).join('');
  $('#strategyList').innerHTML = strategies.map(st =>
    `<button class="opt ${st.k === S.strategyId ? 'on' : ''}" data-strategy="${esc(st.k)}" title="${esc(st.desc || '')}">
      <span class="rd"></span><span class="tx"><b>${esc(st.name)}</b>${st.desc ? `<span>${esc(st.desc)}</span>` : ''}</span>
      <span class="tagx">${esc(st.tag || '')}</span></button>`).join('');

  const tgs = [
    { k: 'pin', name: '窗口置顶', desc: '始终浮在游戏窗口之上', on: S.pinOn },
    { k: 'ov', name: '游戏框选', desc: '在游戏画面上高亮推荐按钮', on: S.overlayOn },
    { k: 'takeover', name: '自动接管', desc: S.hotkeyUnavailable
      ? '全局 F4 注册失败，可用此开关切换'
      : '自动移动鼠标并单击推荐按钮，全局 F4 开启或关闭',
      on: S.takeoverOn, disabled: !rd?.takeover_available || S.paused },
    { k: 'pause', name: '暂停识别', desc: '停止截图与 OCR，保留当前面板', on: S.paused },
    { k: 'keepZ', name: '保留 Z 级藏品', desc: '中标后在物品转换时勾选所有可保留的 Z 级藏品', on: S.keepZ },
    { k: 'keepS', name: '保留 S 级藏品', desc: '中标后在物品转换时勾选所有可保留的 S 级藏品', on: S.keepS },
  ];
  $('#toggles').innerHTML = tgs.map(t => {
    const toggle = `<button class="tg ${t.on ? 'on' : ''}" data-tg="${t.k}" role="switch" aria-checked="${t.on}" ${t.disabled ? 'disabled' : ''}>
      <span class="tx"><b>${t.name}</b><span>${t.desc}</span></span><span class="sw"></span></button>`;
    if (t.k !== 'takeover') return toggle;
    const seconds = S.takeoverFinalBidSeconds;
    return `<div class="takeover-settings">${toggle}
      <div class="takeover-timing">
        <label for="takeoverFinalBidSeconds" id="takeoverFinalBidLabel">剩余 ${seconds} 秒时竞拍</label>
        <div class="takeover-slider" style="--bid-position:${(seconds - 1) * 25}%">
          <input id="takeoverFinalBidSeconds" type="range" min="1" max="5" step="1"
            value="${seconds}" aria-label="自动竞拍时机" aria-valuetext="剩余 ${seconds} 秒时竞拍">
          <div class="takeover-slider-track" aria-hidden="true">
            <div class="takeover-slider-stops"><i></i><i></i><i></i><i></i><i></i></div>
            <span class="takeover-slider-thumb"></span>
          </div>
        </div>
      </div>
    </div>`;
  }).join('');
}

/* ------------------------------------------------------------ 与 Python 通信 */
function call(method, ...args) {
  if (!api) return;
  return api[method](...args).catch(error => console.warn(method, error));
}

function renderTakeover(status) {
  if (status && status.revision >= S.takeoverRevision) {
    if (S.takeoverOn !== status.enabled) {
      $('#takeoverDetail').textContent = status.enabled ? '等待下一帧识别' : '';
    }
    S.takeoverRevision = status.revision;
    S.takeoverOn = status.enabled;
  }
  $('#takeoverAlert').hidden = !S.takeoverOn;
  renderSettings();
}

function receive(ev) {
  if (!ev) return;
  switch (ev.type) {
    case 'ready':
      S.ready = ev;
      S.connected = true;
      S.error = '';
      if (ev.prefs) {
        if (ev.prefs.ocr_device) S.cfg.ocr_device = ev.prefs.ocr_device;
        const validRisks = new Set((ev.risk || []).map(r => r.k));
        if (ev.prefs.risk_mode && (!validRisks.size || validRisks.has(ev.prefs.risk_mode))) {
          S.cfg.risk_mode = ev.prefs.risk_mode;
        } else {
          S.cfg.risk_mode = 'conservative';
        }
        if (typeof ev.prefs.topmost === 'boolean') S.pinOn = ev.prefs.topmost;
        if (typeof ev.prefs.game_overlay === 'boolean') S.overlayOn = ev.prefs.game_overlay;
        const seconds = ev.prefs.takeover_final_bid_seconds;
        if (Number.isInteger(seconds) && seconds >= 1 && seconds <= 5) {
          S.takeoverFinalBidSeconds = seconds;
        }
        S.keepZ = ev.prefs.keep_z === true;
        S.keepS = ev.prefs.keep_s === true;
        if (ev.prefs.strategy_id) S.strategyId = ev.prefs.strategy_id;
        if (typeof ev.prefs.paused === 'boolean') S.paused = ev.prefs.paused;
        if (!params.has('theme') && ['light', 'dark'].includes(ev.prefs.theme)) setTheme(ev.prefs.theme);
      }
      $('#btnPin').classList.toggle('on', S.pinOn);
      renderTakeover(ev.takeover);
      renderHud();
      break;
    case 'takeover':
      renderTakeover(ev);
      break;
    case 'takeover_hotkey_unavailable':
      S.hotkeyUnavailable = true;
      $('#takeoverHotkeyHint').textContent = '，在设置中关闭';
      renderSettings();
      break;
    case 'ocr_status':
      if (S.upd) { S.upd.backend = ev.backend; renderHud(); }
      break;
    case 'update':
      S.upd = ev;
      S.connected = true;
      if (S.takeoverOn && ev.takeover_detail) {
        $('#takeoverDetail').textContent = ev.takeover_detail;
      }
      renderHud();
      break;
    case 'history':
      S.history = ev.rows || [];
      renderStats();
      break;
    case 'detail':
      if (ev.id && ev.data) {
        S.details[ev.id] = ev.data;
        if (S.detailId === ev.id) renderDetail();
      }
      break;
    case 'error':
      S.error = ev.message || '未知错误';
      S.connected = false;
      renderHud();
      break;
    case 'bye':
      S.connected = false;
      renderHud();
      break;
    default:
      break;
  }
}

function openDetail(mid) {
  S.detailId = mid;
  if (S.details[mid]) {
    renderDetail();
  } else {
    renderDetail();
    if (DEMO) {
      /* 演示数据里直接取 */
      const d = window.DEMO && window.DEMO.details && window.DEMO.details[mid];
      if (d) { S.details[mid] = d; renderDetail(); }
    } else {
      call('detail', mid)?.then(receive);
    }
  }
}

function backToHistory() {
  S.detailId = null;
  renderDetail();
  const pos = S.historyPosition;
  S.historyPosition = null;
  if (!pos) return;
  const content = $('#content');
  const row = $('#hist .last-viewed');
  content.scrollTop = row && pos.offset !== null
    ? content.scrollTop + row.getBoundingClientRect().top - content.getBoundingClientRect().top - pos.offset
    : pos.scrollTop;
}

/* ------------------------------------------------------------ 视图 / 主题 */
function setView(v) {
  S.view = v;
  document.querySelectorAll('.tab').forEach(n => n.classList.toggle('on', n.dataset.view === v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + v));
  $('#content').scrollTop = 0;
  if (v === 'stats') renderStats();
  if (v === 'settings') renderSettings();
}

function setTheme(th) {
  S.theme = th;
  document.documentElement.dataset.theme = th;
  $('#btnTheme').classList.toggle('on', th === 'light');
  try { localStorage.setItem('zzz-theme', th); } catch (_) { /* 忽略 */ }
}

/* ------------------------------------------------------------ 演示模式 */
const DEMO_SCENES = {
  idle: { color: '#888888', stage: 'idle', round: 0, head: '未找到游戏窗口', detail: '请打开绝区零的窗口模式', ms: 0, backend: 'CPU', logged: '待机', saved: false },
  lobby: { color: '#ffaa44', stage: 'lobby', round: 0, head: '👉 请点击右下角「匹配」开始对局', detail: '当前配置：新贵场 (入场 50,000 · 起拍 25万 · 加价 25万)', ms: 92, backend: 'TRT-RTX', logged: '待机', saved: false },
  matching: { color: '#66d9ef', stage: 'matching', round: 0, head: '⏳ 正在匹配对手，请稍候…', detail: '当前排队：新贵场 | 匹配成功后将提示您点确认', ms: 88, backend: 'TRT-RTX', logged: '待机', saved: false },
  buy: { color: '#ffaa44', stage: 'buy', round: 4, head: '🛒 建议买第 2 条 (单条性价比最高)', detail: '「所有占格恰好为2格的藏品，其平均单件价值为？」 报价 12,000\n买下后请点右下角「线索」同步数值，再点「继续」', ms: 146, backend: 'TRT-RTX', logged: '记录中…', saved: false, withBoard: true },
  clue_bid: { color: '#ffaa44', stage: 'clue_bid', round: 4, head: '🔨 选 选项2 -> 上限 35万', detail: '三条竞拍线索估值排序：\n① 完整信息  → 上限 22万\n② 品类+轮廓 → 上限 35万 ← 推荐\n③ 品质+轮廓 → 上限 18万', ms: 152, backend: 'TRT-RTX', logged: '记录中…', saved: false, withBoard: true },
  final_go: { color: '#55ff88', stage: 'final_bid', round: 5, head: '⚡ 最后8s！可跟到 375万 (上限 400万)', detail: '当前最高 350万 · 下口 375万 · 仍在上限内\n超线即停手，等 25% 分红', ms: 118, backend: 'TRT-RTX', logged: '记录中…', saved: false, withBoard: true },
  final_stop: { color: '#ff5555', stage: 'final_bid', round: 5, head: '🛑 放弃！下口 425万 > 上限 400万（等分25%）', detail: '对手已抬到 400万，下口需 425万，超出上限\n停手可白嫖 25% 分红，稳健策略下不接盘', ms: 121, backend: 'TRT-RTX', logged: '记录中…', saved: false, withBoard: true },
  settle: { color: '#55ff88', stage: 'settle', round: 5, head: '🏁 未中标 -6.7万 · 盒子 638.0万 → 请点下方「下一步」', detail: '对手 430.3万 成交 · 盒子实际 638.0万 · 对手净赚 207.7万\n本局估值 502.6万（低估 135.4万）· 明牌 4 件', ms: 96, backend: 'TRT-RTX', logged: '已记录本局', saved: true, withBoard: true, noEv: true },
};

function demoUpdate(sceneKey) {
  const sc = DEMO_SCENES[sceneKey] || DEMO_SCENES.final_go;
  const D = window.DEMO || {};
  const board = D.board;
  return {
    type: 'update',
    head: sc.head, detail: sc.detail, color: sc.color,
    ev: sc.noEv ? null : (board ? board.prediction : null),
    stage: sc.stage, round: sc.round, timer: null,
    board: sc.withBoard && board ? board.board : null,
    text_clues: sc.withBoard && board ? board.text_clues : [],
    spent: board && board.pre_auction ? board.pre_auction.spent : 0,
    max_bid_seen: 4250000,
    match_id: 'demo',
    active: true,
    settle_saved: sc.saved,
    frame_ms: sc.ms, backend: sc.backend, logged: sc.logged,
    tier_name: '新贵场', cell_ev: 31500,
  };
}

function demoReady() {
  return {
    type: 'ready', protocol: 1, version: '1.1', rule_updated: '规则更新于2026年12月5号',
    tier: { name: '新贵场', entry_fee: 50000, start_bid: 250000, bid_step: 250000, cell_ev: 31500 },
    devices: [
      { spec: 'cpu', name: 'CPU 模式', desc: 'ONNX Runtime 多线程', tag: 'Compatible', ready: true },
      { spec: 'dml:0', name: 'DML 0 · RTX 4060 Laptop', desc: '8.0GB 独显 · DirectML', tag: 'All GPU', ready: true },
      { spec: 'trt_rtx:0', name: 'TRT-RTX 0 · RTX 4060 Laptop', desc: 'TensorRT-RTX · 已装插件', tag: 'RTX Only', ready: true },
    ],
    risk: [
      { k: 'conservative', name: '稳健', desc: '防亏优先 · 稳健停手', menu: '稳健防亏（新贵容亏15万 / 富豪P25控险）' },
      { k: 'neutral', name: '中性', desc: '预估仓位 - 已投资', menu: '中性估价（预估仓位 - 已投资）' },
      { k: 'aggressive', name: '激进', desc: '高弹性 · 冲刺抢包', menu: '激进博包（新贵容亏40~50万 / 富豪P50抢包）' },
    ],
    prefs: { ocr_device: 'trt_rtx:0', risk_mode: 'conservative', topmost: true, game_overlay: true },
    strategies: [
      { k: '1207', name: '新贵场-星见雅', desc: '', target_tier: 'mid', tag: '1207.json' },
      { k: 'exact_calc', name: '富豪场-叶瞬光', desc: '', target_tier: 'vip', tag: 'exact_calc.json' },
    ],
  };
}

function startDemo() {
  const load = () => {
    const D = window.DEMO || {};
    onBridge(demoReady());
    S.history = D.history || [];
    /* 演示数据异步加载，若已打开详情则补上 */
    if (S.detailId && D.details && D.details[S.detailId]) {
      S.details[S.detailId] = D.details[S.detailId];
    }
    renderStats();
    const order = ['idle', 'lobby', 'matching', 'buy', 'clue_bid', 'final_go', 'final_stop', 'settle'];
    let idx = Math.max(0, order.indexOf(S.demoScene));
    onBridge(demoUpdate(order[idx]));
    if (params.has('scene')) return;      /* 固定场景，便于截图核对 */
    setInterval(() => {
      idx = (idx + 1) % order.length;
      onBridge(demoUpdate(order[idx]));
    }, 2600);
  };
  if (window.DEMO) { load(); return; }
  const s = document.createElement('script');
  s.src = 'demo-data.js';
  s.onload = load;
  s.onerror = () => {
    S.error = '演示数据 demo-data.js 缺失';
    renderHud();
  };
  document.head.appendChild(s);
}

/* ------------------------------------------------------------ 事件绑定 */
function bind() {
  $('#tabs').addEventListener('click', e => {
    const b = e.target.closest('.tab'); if (!b) return;
    if (b.dataset.view === 'stats' && S.detailId) {
      if (S.view !== 'stats') setView('stats');
      backToHistory();
      return;
    }
    setView(b.dataset.view);
  });

  $('#btnTheme').addEventListener('click', () => {
    setTheme(S.theme === 'dark' ? 'light' : 'dark');
    call('set_theme', S.theme);
  });
  $('#btnPin').addEventListener('click', e => {
    S.pinOn = !S.pinOn;
    e.currentTarget.classList.toggle('on', S.pinOn);
    call('set_topmost', S.pinOn);
    renderSettings();
  });
  $('#btnMinimize').addEventListener('click', () => call('minimize'));
  $('#btnClose').addEventListener('click', () => call('close'));
  $('.titlebar').addEventListener('mousedown', e => {
    if (e.button !== 0 || e.target.closest('button')) return;
    e.preventDefault();
    call('drag_window');
  });

  $('#hist').addEventListener('click', e => {
    const b = e.target.closest('[data-mid]'); if (!b) return;
    openDetail(b.dataset.mid);
  });
  $('#btnBack').addEventListener('click', backToHistory);

  const settingsView = $('#v-settings');
  let saveBidTiming = Promise.resolve();
  settingsView.addEventListener('input', e => {
    const slider = e.target;
    if (slider.id === 'takeoverFinalBidSeconds') {
      const seconds = slider.valueAsNumber;
      const label = `剩余 ${seconds} 秒时竞拍`;
      $('#takeoverFinalBidLabel').textContent = label;
      slider.setAttribute('aria-valuetext', label);
      slider.parentElement.style.setProperty('--bid-position', `${(seconds - 1) * 25}%`);
    }
  });
  settingsView.addEventListener('change', e => {
    if (e.target.id === 'takeoverFinalBidSeconds') {
      const seconds = e.target.valueAsNumber;
      S.takeoverFinalBidSeconds = seconds;
      saveBidTiming = saveBidTiming.then(() => call('set_takeover_final_bid_seconds', seconds));
    }
  });
  settingsView.addEventListener('click', e => {
    const b = e.target.closest('[data-dev],[data-perf],[data-risk],[data-tg],[data-strategy]'); if (!b) return;
    if (b.dataset.strategy) {
      S.strategyId = b.dataset.strategy;
      call('set_strategy', S.strategyId)?.then(res => {
        if (res && S.ready && S.ready.tier && typeof res.cell_ev === 'number') {
          S.ready.tier.cell_ev = res.cell_ev;
          renderSettings();
        }
      });
      renderSettings();
      return;
    }
    if (b.dataset.dev) S.cfg.ocr_device = b.dataset.dev;
    if (b.dataset.risk) S.cfg.risk_mode = b.dataset.risk;
    if (b.dataset.tg) {
      if (b.dataset.tg === 'pin') {
        S.pinOn = !S.pinOn;
        $('#btnPin').classList.toggle('on', S.pinOn);
        call('set_topmost', S.pinOn);
      } else if (b.dataset.tg === 'ov') {
        S.overlayOn = !S.overlayOn;
        call('set_overlay', S.overlayOn);
      } else if (b.dataset.tg === 'takeover') {
        b.disabled = true;
        call('set_takeover', !S.takeoverOn)?.then(renderTakeover);
        return;
      } else if (b.dataset.tg === 'pause') {
        S.paused = !S.paused;
      } else if (b.dataset.tg === 'keepZ' || b.dataset.tg === 'keepS') {
        const key = b.dataset.tg;
        S[key] = !S[key];
        call('set_retention', key.slice(-1), S[key]);
      }
    }
    renderSettings();
    renderHud();
    if (!b.dataset.tg || b.dataset.tg === 'pause') {
      call('configure', S.cfg.ocr_device, S.cfg.risk_mode, S.paused);
    }
  });

  document.querySelectorAll('.rz').forEach(el => {
    el.addEventListener('mousedown', e => {
      if (e.button !== 0) return;
      e.preventDefault();
      call('resize', el.dataset.rz);
    });
  });

  /* 窗口缩放后重排棋盘 */
  let rzTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(rzTimer);
    rzTimer = setTimeout(() => { if (S.detailId) renderDetail(); }, 120);
  });
}

/* ------------------------------------------------------------ 启动 */
function boot() {
  setTheme(S.theme);
  bind();
  renderSettings();
  renderHud();
  renderStats();

  /* 调试参数：?view=hud|stats|settings & ?detail=<match_id> */
  const v = params.get('view');
  if (v && ['hud', 'stats', 'settings'].includes(v)) setView(v);
  const mid = params.get('detail');
  if (mid) {
    setView('stats');
    openDetail(mid);
  }

  if (DEMO) { startDemo(); return; }

  window.auctionReceive = receive;
  const connect = async () => {
    api = window.pywebview.api;
    try {
      const events = await api.connect();
      events.forEach(receive);
      if (S.detailId) openDetail(S.detailId);
    } catch (error) {
      receive({ type: 'error', message: String(error) });
    }
  };
  if (window.pywebview?.api?.connect) connect();
  else window.addEventListener('pywebviewready', connect, { once: true });
}

boot();
})();
