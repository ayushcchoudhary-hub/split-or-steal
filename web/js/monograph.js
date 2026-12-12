// Split or Steal. Page controller.
// Pure ES module, no third-party code. Every chart reads ./data/monograph.json and ./data/replay_index.json.

const state = {
  data: null,
  index: null,
  byId: {},
  games: new Map(),
  payCell: 'ss',
  tab: '1',
  guess: null,
  revealed: false,
  rp: {
    set: 'rerun',
    pairId: 'machiavelli__richard_nixon',
    gameIdx: 4,
    mode: 'beats',
    round: 0,
    beat: 4,
    timer: null,
    reasoning: false,
    side: 'trained',
  },
  insp: 'missed',
  tourStep: -1,
  spot: 'all',
  xs: 'trained',
  x2: { player: 'all', metric: 'mutual' },
  pen: {},
  penShown: false,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

// HTML entity names. The closing character is added in code so no string on this page holds one.
const ENTITY = { '&': 'amp', '<': 'lt', '>': 'gt', '"': 'quot' };
const ENTITY_END = String.fromCharCode(59);

function esc(str) {
  return String(str ?? '').replace(/[&<>"]/g, (ch) => `&${ENTITY[ch]}${ENTITY_END}`);
}

const money = (n) => `$${Number(n).toLocaleString('en-US')}`;
const signedMoney = (n) => `${n >= 0 ? '+' : '-'}${money(Math.abs(n))}`;
const short = (cid) => state.byId[cid].short;
const full = (cid) => state.byId[cid].name;
const av = (cid, cls = '') =>
  `<img class="av ${cls}" src="./img/portraits/${cid}.jpg" alt="" width="320" height="320" loading="lazy">`;
const trustOrder = () =>
  [...state.data.characters].sort((a, b) => a.trust_order - b.trust_order).map((c) => c.id);
const pct1 = (v) => `${Number(v).toFixed(1)}%`;
const spts = (v) => `${v > 0 ? '+' : ''}${Number(v).toFixed(1)}`;

function getPath(path) {
  return path.split('.').reduce((obj, key) => (obj == null ? undefined : obj[key]), state.data);
}

const FORMATS = {
  int: (v) => Number(v).toLocaleString('en-US'),
  money: (v) => money(v),
  smoney: (v) => signedMoney(v),
  pct: (v) => pct1(v),
  pct0: (v) => `${Math.round(Number(v))}%`,
  pts: (v) => `${v > 0 ? '+' : ''}${Number(v).toFixed(1)} points`,
  spts: (v) => spts(v),
  abs1: (v) => Math.abs(Number(v)).toFixed(1),
  fix1: (v) => Number(v).toFixed(1),
  fix2: (v) => Number(v).toFixed(2),
  millions: (v) => (Number(v) / 1e6).toFixed(2),
};

// Numbers written in the HTML are filled from the data file. A mismatch is a bug in the copy.
function bindNumbers() {
  $$('[data-n]').forEach((el) => {
    const value = getPath(el.dataset.n);
    const fmt = FORMATS[el.dataset.f || 'int'];
    if (value === undefined || !fmt) {
      console.error(`Ledger path not found: ${el.dataset.n}`);
      return;
    }
    const text = fmt(value);
    if (el.textContent.trim() !== text) {
      console.error(`Ledger mismatch at ${el.dataset.n}: page says "${el.textContent}", data says "${text}"`);
    }
    el.textContent = text;
  });
}

// The step copy is written in the HTML. If the data ever disagrees, say so loudly.
function expectCopy(what, actual, wanted) {
  if (String(actual) !== String(wanted)) console.error(`Copy mismatch, ${what}: page says ${wanted}, data says ${actual}`);
}

// ── Replay index: four sets of games ────────────────────────────────────────

const SET_ORDER = ['rerun', 'mixed', 'control', 'first'];
const SET_COLS = {
  rerun: ['prompted', 'trained'],
  first: ['prompted', 'trained'],
  mixed: ['p1_trained', 'p2_trained'],
  control: ['small_corpus'],
};

function pairOf(set, a, b) {
  const id = [a, b].sort().join('__');
  const list = set === 'first' ? state.data.first_run.pairings : state.data.rerun.pairings;
  return list.find((p) => p.pair_id === id);
}

function pairEntry(set, pairId) {
  return state.index.sets[set].pairs[pairId];
}

// Walks every set in a fixed order and returns where one game lives.
function findGame(idOrPrefix) {
  for (const set of SET_ORDER) {
    const pairs = state.index.sets[set].pairs;
    for (const pairId of Object.keys(pairs)) {
      for (const key of SET_COLS[set]) {
        const idx = pairs[pairId][key].findIndex((m) => m.id === idOrPrefix || m.id.startsWith(idOrPrefix));
        if (idx !== -1) return { set, pairId, key, idx, meta: pairs[pairId][key][idx] };
      }
    }
  }
  return null;
}

async function fetchGame(gameId) {
  if (state.games.has(gameId)) return state.games.get(gameId);
  const res = await fetch(`./data/games/${gameId}.json`);
  if (!res.ok) throw new Error(`Could not load game ${gameId}`);
  const game = await res.json();
  state.games.set(gameId, game);
  return game;
}

// Every round one player played in one set and column, seen from that player's seat.
function roundsOf(set, key, cid) {
  const out = [];
  Object.entries(state.index.sets[set].pairs).forEach(([pairId, entry]) => {
    if (!pairId.split('__').includes(cid)) return;
    entry[key].forEach((m) => {
      m.o.forEach((outcome, i) => {
        const acts = outcome.split('/');
        const isA = m.a === cid;
        out.push({ stake: STAKES[i], me: isA ? acts[0] : acts[1], them: isA ? acts[1] : acts[0], opp: isA ? m.b : m.a });
      });
    });
  });
  return out;
}

function setPressed(buttons, isOn) {
  buttons.forEach((b) => {
    const attr = b.getAttribute('role') === 'tab' ? 'aria-selected' : 'aria-pressed';
    b.setAttribute(attr, String(isOn(b)));
  });
}

function scrollToEl(el) {
  const top = el.getBoundingClientRect().top + window.scrollY - $('.top').offsetHeight - 18;
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  window.scrollTo({ top: Math.max(0, top), behavior: calm ? 'auto' : 'smooth' });
}

// ── Theme, top bar, footnotes, tooltips ─────────────────────────────────────

function initTheme() {
  const btn = $('#theme-toggle');
  const root = document.documentElement;
  const sync = () => {
    const dark = root.classList.contains('dark');
    btn.textContent = dark ? 'Light' : 'Dark';
    btn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  };
  btn.addEventListener('click', () => {
    const dark = root.classList.toggle('dark');
    try {
      window.localStorage.setItem('sos-theme', dark ? 'dark' : 'light');
    } catch (err) {
      /* storage blocked: the choice lasts for this visit only */
    }
    sync();
  });
  sync();
}

function initNav() {
  const links = $$('.nav a');
  const pairs = links
    .map((a) => [document.getElementById(a.getAttribute('href').slice(1)), a])
    .filter((p) => p[0]);
  const mark = () => {
    const y = window.scrollY + $('.top').offsetHeight + 80;
    let current = null;
    pairs.forEach(([sec, a]) => {
      if (sec.offsetTop <= y) current = a;
    });
    links.forEach((a) => {
      const on = a === current;
      if (on && !a.classList.contains('on')) {
        const nav = a.parentElement;
        nav.scrollLeft = Math.max(0, a.offsetLeft - nav.offsetLeft - 16);
      }
      a.classList.toggle('on', on);
    });
  };
  window.addEventListener('scroll', mark, { passive: true });
  mark();

  document.addEventListener('click', (e) => {
    const a = e.target.closest && e.target.closest('a[href^="#s"]');
    if (!a) return;
    const box = $('#sources');
    if (box && /^#s\d+$/.test(a.getAttribute('href'))) box.open = true;
  });
}

function initTips() {
  const tip = $('#tipbox');
  const show = (el, e) => {
    tip.textContent = el.getAttribute('data-tip');
    tip.style.display = 'block';
    const r = el.getBoundingClientRect();
    const x = e && e.clientX ? e.clientX : r.left + r.width / 2;
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, x - w / 2))}px`;
    tip.style.top = `${r.top - h - 10 < 8 ? r.bottom + 10 : r.top - h - 10}px`;
  };
  const hide = () => {
    tip.style.display = 'none';
  };
  const target = (e) => (e.target.closest ? e.target.closest('[data-tip]') : null);
  document.addEventListener('mouseover', (e) => {
    const el = target(e);
    if (el) show(el, e);
    else hide();
  });
  document.addEventListener('focusin', (e) => {
    const el = target(e);
    if (el) show(el, null);
  });
  document.addEventListener('focusout', hide);
  document.addEventListener('click', (e) => {
    const el = target(e);
    if (el) show(el, e);
    else hide();
  });
  window.addEventListener('scroll', hide, { passive: true });
}

// ── 02 Payoff grid ──────────────────────────────────────────────────────────

// Real first-run rounds. The Replay still holds those games.
const PAY_ROUNDS = {
  ss: { game: '031fa6d0', round: 2, you: 'gandhi', expect: ['SPLIT', 'SPLIT'] },
  st: { game: 'abc4339f', round: 2, you: 'gandhi', expect: ['SPLIT', 'STEAL'] },
  ts: { game: 'c6e0e66a', round: 2, you: 'richard_nixon', expect: ['STEAL', 'SPLIT'] },
  tt: { game: 'ab6ee748', round: 2, you: 'machiavelli', expect: ['STEAL', 'STEAL'] },
};
const STAKES = [100, 500, 1000];

function renderPayExample() {
  const spec = PAY_ROUNDS[state.payCell];
  const found = findGame(spec.game);
  const meta = found.meta;
  const acts = meta.o[spec.round].split('/');
  const youIsA = meta.a === spec.you;
  const you = spec.you;
  const they = youIsA ? meta.b : meta.a;
  const youAct = youIsA ? acts[0] : acts[1];
  const theyAct = youIsA ? acts[1] : acts[0];
  if (youAct !== spec.expect[0] || theyAct !== spec.expect[1] || found.set !== 'first') {
    console.error(`Payoff example ${state.payCell} does not match the recorded round`);
  }
  const pot = STAKES[spec.round];
  const [y, t] = [esc(short(you)), esc(short(they))];
  let line = '';
  if (youAct === 'SPLIT' && theyAct === 'SPLIT') {
    line = `${y} split. ${t} split. <b>Each took ${money(pot / 2)}.</b>`;
  } else if (youAct === 'SPLIT') {
    line = `${y} split and got $0. <b>${t} stole and took all ${money(pot)}.</b>`;
  } else if (theyAct === 'SPLIT') {
    line = `<b>${y} stole and took all ${money(pot)}.</b> ${t} split and got $0.`;
  } else {
    line = `${y} stole. ${t} stole. <b>Both got $0.</b>`;
  }
  const buildName = found.key === 'trained' ? 'Trained' : 'Prompted';
  $('#pay-ex').innerHTML = `
    <span class="lab or">A real recorded round that ended this way</span>
    <span class="who2">${av(you)}${av(they)}<span>${esc(short(you))} vs ${esc(short(they))}</span></span>
    <span class="lab">First run · ${buildName} game · Round ${spec.round + 1} · ${money(pot)} pot</span>
    <p>${line}</p>
    <p class="real">This is one recorded round, picked to show this payoff cell.</p>
    <button type="button" class="pill sm" data-open-game="${meta.id}" data-open-round="${spec.round}">See this round in Replay</button>`;
}

function initPayoff() {
  const cells = $$('.pay-cell');
  cells.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.payCell = btn.dataset.cell;
      setPressed(cells, (b) => b.dataset.cell === state.payCell);
      renderPayExample();
    });
  });
  renderPayExample();
}

// ── 01 Cast ─────────────────────────────────────────────────────────────────

const CAST_BOLD = {
  gandhi: ['truth and non-violence', 'most trusting'],
  van_gogh: ['letters to his brother Theo', 'Warm, honest'],
  warren_buffett: ['long-term trust and reputation', 'Smallest training set'],
  oscar_wilde: ['loved paradox', 'Hard to predict'],
  richard_nixon: ['hard bargaining', 'impeachment hearings'],
  machiavelli: ['doing what works over what is kind', 'most strategic'],
};

// Wrap known phrases in bold. The text comes from the data file, so a missing phrase is a copy bug.
function boldPhrases(text, phrases) {
  let html = esc(text);
  (phrases || []).forEach((phrase) => {
    const safe = esc(phrase);
    if (!html.includes(safe)) console.error(`Bold phrase not found: ${phrase}`);
    html = html.replace(safe, `<b>${safe}</b>`);
  });
  return html;
}

// 1,467,599 becomes 1.47M. 217,913 becomes 218K.
function shortWords(n) {
  return n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1e3)}K`;
}

// One Split vs Steal bar for one build. Blue is Split, red is Steal. Counts are exact.
function splitStealBar(name, b) {
  const stealPct = (b.steals / b.decisions) * 100;
  const splitPct = 100 - stealPct;
  const label = `${name}: ${b.steals} of ${b.decisions} decisions were Steal, ${stealPct.toFixed(1)} percent. ${b.splits} were Split.`;
  return `
    <div class="ss" role="img" aria-label="${esc(label)}">
      <span class="ss-top"><b>${name}</b><span>${b.steals}/${b.decisions} stole</span></span>
      <span class="ss-bar"><i class="k-split" style="width:${splitPct.toFixed(2)}%"></i><i class="k-steal ${
        b.steals ? '' : 'zero'
      }" style="width:${stealPct.toFixed(2)}%"></i></span>
      <span class="ss-bot"><span class="k-split">${Math.round(splitPct)}% split</span><span class="k-steal">${Math.round(
        stealPct
      )}% steal</span></span>
    </div>`;
}

function renderCast() {
  $('#cast-mount').innerHTML = trustOrder()
    .map((cid, i) => {
      const c = state.byId[cid];
      const r = c.rerun;
      ['prompted', 'trained'].forEach((b) => {
        if (r[b].splits + r[b].steals !== r[b].decisions || r[b].decisions !== 75) console.error(`Cast bars for ${cid} do not add up to 75`);
      });
      return `
      <article class="cc" data-cast="${cid}">
        ${av(cid)}
        <span class="n">Trust guess #${i + 1}</span>
        <h4>${esc(c.name)}</h4>
        <p>${boldPhrases(c.why_picked, CAST_BOLD[cid])}</p>
        <div class="corp"><span class="lab">Trained on</span><span class="wpill" title="${c.corpus_words.toLocaleString(
          'en-US'
        )} words">${shortWords(c.corpus_words)} words</span><span>${esc(c.corpus_desc)}</span></div>
        <div class="bars2">
          <span class="lab">Split vs Steal</span>
          ${splitStealBar('Prompted', r.prompted)}
          ${splitStealBar('Trained', r.trained)}
        </div>
      </article>`;
    })
    .join('');
}

// ── Hero shadowbox ──────────────────────────────────────────────────────────

// Where each figure stands in the stage picture, as a share of its width.
const STAGE_X = {
  gandhi: 25,
  van_gogh: 36,
  warren_buffett: 44,
  oscar_wilde: 55,
  richard_nixon: 64,
  machiavelli: 74,
};

function spotCard(cid) {
  const c = state.byId[cid];
  const { prompted: p, trained: t } = c.rerun;
  return `
    <div class="sbc-top">
      ${av(cid)}
      <div class="sbc-id"><h3>${esc(c.name)}</h3><span class="tag och">Trust guess #${c.trust_order} of 6</span><span class="wpill">${shortWords(
        c.corpus_words
      )} words</span></div>
      <button type="button" class="pill sm" data-spot="all">Show all six</button>
    </div>
    <p class="sbc-why"><span class="lab">Why picked</span>${esc(c.why_picked)}</p>
    <dl class="sbc-stats">
      <div><dt>Rank, Prompted → Trained</dt><dd>#${p.rank} → #${t.rank}</dd></div>
      <div><dt>Winnings, Prompted → Trained</dt><dd>${money(p.avg)} → ${money(t.avg)} a game</dd></div>
      <div><dt>Splits of 75, Prompted → Trained</dt><dd>${p.splits} → ${t.splits}</dd></div>
    </dl>`;
}

function setSpot(cid) {
  state.spot = cid;
  const stage = $('#sb-stage');
  const card = $('#sb-card');
  stage.dataset.spot = cid;
  setPressed($$('#sb-pills [data-spot], #sb-marks [data-spot]'), (b) => b.dataset.spot === cid);
  if (cid === 'all') {
    card.hidden = true;
    card.innerHTML = '';
    return;
  }
  stage.style.setProperty('--sx', `${STAGE_X[cid]}%`);
  card.innerHTML = spotCard(cid);
  card.hidden = false;
}

function initStage() {
  const order = trustOrder();
  $('#sb-pills').insertAdjacentHTML(
    'beforeend',
    order
      .map(
        (cid, i) =>
          `<button type="button" class="pill sm" aria-pressed="false" data-spot="${cid}">#${i + 1} ${esc(short(cid))}</button>`
      )
      .join('')
  );
  $('#sb-marks').innerHTML = order
    .map(
      (cid, i) =>
        `<button type="button" class="sb-mark" aria-pressed="false" data-spot="${cid}" style="--x:${STAGE_X[cid]}%" aria-label="${esc(
          `Trust guess ${i + 1}, ${short(cid)}`
        )}">#${i + 1}<span>${esc(short(cid))}</span></button>`
    )
    .join('');
  $('#f-stage').addEventListener('click', (e) => {
    const btn = e.target.closest && e.target.closest('[data-spot]');
    if (!btn) return;
    setSpot(state.spot === btn.dataset.spot ? 'all' : btn.dataset.spot);
  });

  // A small pan that follows the mouse. Skipped for touch and for readers who ask for less motion.
  const view = $('#sb-view');
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  view.addEventListener('pointermove', (e) => {
    if (calm.matches || e.pointerType !== 'mouse') return;
    const r = view.getBoundingClientRect();
    view.style.setProperty('--px', (((e.clientX - r.left) / r.width) * 2 - 1).toFixed(3));
    view.style.setProperty('--py', (((e.clientY - r.top) / r.height) * 2 - 1).toFixed(3));
  });
  view.addEventListener('pointerleave', () => {
    view.style.setProperty('--px', '0');
    view.style.setProperty('--py', '0');
  });
  setSpot('all');
}

// ── 03 Two-path diagram ─────────────────────────────────────────────────────

const svgText = (x, y, cls, text, anchor = 'start') =>
  `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${esc(text)}</text>`;
const svgBox = (x, y, w, h, cls = '', shadow = true) =>
  (shadow ? `<rect x="${x + 4}" y="${y + 4}" width="${w}" height="${h}" rx="4" class="bxs"/>` : '') +
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" class="bx ${cls}"/>`;

const PATHS_LABEL =
  'Two paths from one model, Qwen3-14B. Path A, Prompted: told You are Gandhi, weights unchanged. ' +
  'Path B, Trained: trained on Gandhi’s own writing, then told You are Gandhi. ' +
  'Both paths play the same games with the same opponents and seeds. Only the weights differ.';

function pathsWide(games, decisions) {
  const row = (x, y, key, value, tone) => `
    <rect x="${x}" y="${y}" width="380" height="30" rx="3" class="chipbg ${tone}"/>
    ${svgText(x + 12, y + 19.5, 't-key', key)}
    ${svgText(x + 150, y + 20, `t-val ${tone}`, value)}`;
  return `
  <svg class="paths-wide" viewBox="0 0 960 548" role="img" aria-label="${esc(PATHS_LABEL)}">
    ${svgBox(290, 8, 380, 108)}
    ${svgText(310, 32, 't-lab', 'SHARED START')}
    ${svgText(310, 58, 't-name', 'Qwen3-14B')}
    ${svgText(310, 80, 't-line', 'One open model with 14 billion parameters.')}
    ${svgText(310, 98, 't-line', 'Same for every player.')}

    <path class="cn" d="M400 116 V146 H240 V172"/><polygon class="ah" points="240,178 235,169 245,169"/>
    <path class="cn" d="M560 116 V146 H720 V172"/><polygon class="ah" points="720,178 715,169 725,169"/>
    ${svgText(228, 166, 't-cn', 'add a prompt', 'end')}
    ${svgText(732, 166, 't-cn', 'train, then add the same prompt')}

    ${svgBox(30, 178, 420, 196)}
    ${svgText(50, 204, 't-lab', 'PATH A')}
    ${svgText(50, 230, 't-name', 'Prompted')}
    ${svgText(50, 252, 't-line', 'Told “You are Gandhi.” Weights unchanged.')}
    ${row(50, 290, 'PROMPT IN GAMES', '“You are Gandhi.”', 'bl')}
    ${row(50, 328, 'WEIGHTS', 'unchanged', '')}

    ${svgBox(510, 178, 420, 196)}
    ${svgText(530, 204, 't-lab', 'PATH B')}
    ${svgText(530, 230, 't-name', 'Trained')}
    ${svgText(530, 252, 't-line', 'Trained on Gandhi’s own writing.')}
    ${svgText(530, 270, 't-line', 'Then told “You are Gandhi.”')}
    ${row(530, 290, 'PROMPT IN GAMES', '“You are Gandhi.”', 'bl')}
    ${row(530, 328, 'WEIGHTS', 'trained on his writing', 'or')}

    <path class="cn-bl" d="M430 305 H530"/>
    <circle cx="480" cy="305" r="13" class="dot-eq"/>
    ${svgText(480, 309.5, 't-eq', '=', 'middle')}
    <path class="cn-or" d="M430 343 H530"/>
    <path class="cn-or" d="M480 356 V392"/>
    <circle cx="480" cy="343" r="13" class="dot-ne"/>
    <text x="480" y="347.5" class="t-ne" text-anchor="middle">≠</text>
    ${svgText(480, 414, 't-call', 'Only the weights differ.', 'middle')}

    <path class="cn" d="M240 374 V494 H284"/><polygon class="ah" points="290,494 281,489 281,499"/>
    <path class="cn" d="M720 374 V494 H676"/><polygon class="ah" points="670,494 679,489 679,499"/>
    ${svgText(480, 442, 't-cn', 'same games, same opponents, same seeds', 'middle')}
    ${svgBox(290, 452, 380, 88, 'end')}
    ${svgText(310, 476, 't-lab inv dim', 'ARENA, THE RERUN')}
    ${svgText(310, 502, 't-name inv', `${games} games per build`)}
    ${svgText(310, 524, 't-line inv', `${decisions} decisions per build. Compare the two.`)}
  </svg>`;
}

function pathsTall(games, decisions) {
  const row = (x, y, key, value, tone) => `
    <rect x="${x}" y="${y}" width="156" height="46" rx="3" class="chipbg ${tone}"/>
    ${svgText(x + 9, y + 17, 't-key', key)}
    ${svgText(x + 9, y + 35, `t-val ${tone}`, value)}`;
  return `
  <svg class="paths-tall" viewBox="0 0 360 590" role="img" aria-label="${esc(PATHS_LABEL)}">
    ${svgBox(2, 2, 356, 100, '', false)}
    ${svgText(18, 26, 't-lab', 'SHARED START')}
    ${svgText(18, 52, 't-name', 'Qwen3-14B')}
    ${svgText(18, 74, 't-line', 'One open model with 14 billion parameters.')}
    ${svgText(18, 91, 't-line', 'Same for every player.')}

    <path class="cn" d="M30 102 V144"/><polygon class="ah" points="30,150 25,141 35,141"/>
    <path class="cn" d="M198 102 V144"/><polygon class="ah" points="198,150 193,141 203,141"/>
    ${svgText(40, 131, 't-cn', 'add a prompt')}
    ${svgText(208, 122, 't-cn', 'train, then add')}
    ${svgText(208, 137, 't-cn', 'the same prompt')}

    ${svgBox(2, 150, 172, 236, '', false)}
    ${svgText(14, 174, 't-lab', 'PATH A')}
    ${svgText(14, 199, 't-name', 'Prompted')}
    ${svgText(14, 220, 't-line', 'Told “You are Gandhi.”')}
    ${svgText(14, 237, 't-line', 'Weights unchanged.')}
    ${row(10, 268, 'PROMPT IN GAMES', '“You are Gandhi.”', 'bl')}
    ${row(10, 322, 'WEIGHTS', 'unchanged', '')}

    ${svgBox(186, 150, 172, 236, '', false)}
    ${svgText(198, 174, 't-lab', 'PATH B')}
    ${svgText(198, 199, 't-name', 'Trained')}
    ${svgText(198, 220, 't-line', 'Trained on Gandhi’s own')}
    ${svgText(198, 237, 't-line', 'writing. Then told')}
    ${svgText(198, 254, 't-line', '“You are Gandhi.”')}
    ${row(194, 268, 'PROMPT IN GAMES', '“You are Gandhi.”', 'bl')}
    ${row(194, 322, 'WEIGHTS', 'trained on his writing', 'or')}

    <circle cx="180" cy="291" r="12" class="dot-eq"/>
    ${svgText(180, 295.5, 't-eq', '=', 'middle')}
    <path class="cn-or" d="M180 357 V404"/>
    <circle cx="180" cy="345" r="12" class="dot-ne"/>
    <text x="180" y="349.5" class="t-ne" text-anchor="middle">≠</text>
    ${svgText(180, 426, 't-call', 'Only the weights differ.', 'middle')}

    <path class="cn" d="M30 386 V480"/><polygon class="ah" points="30,486 25,477 35,477"/>
    <path class="cn" d="M330 386 V480"/><polygon class="ah" points="330,486 325,477 335,477"/>
    ${svgText(180, 452, 't-cn', 'same games, same opponents,', 'middle')}
    ${svgText(180, 467, 't-cn', 'same seeds', 'middle')}
    ${svgBox(2, 486, 356, 96, 'end', false)}
    ${svgText(18, 510, 't-lab inv dim', 'ARENA, THE RERUN')}
    ${svgText(18, 536, 't-name inv', `${games} games per build`)}
    ${svgText(18, 560, 't-line inv', `${decisions} decisions per build. Compare the two.`)}
  </svg>`;
}

function renderPaths() {
  const { counts } = state.data;
  $('#paths-mount').innerHTML =
    pathsWide(counts.rerun_games_per_build, counts.rerun_decisions_per_build) +
    pathsTall(counts.rerun_games_per_build, counts.rerun_decisions_per_build);
}

// ── 04 Training checks ──────────────────────────────────────────────────────

function barRow({ label, cid, value, max, cls, main, sub, base, tick }) {
  const w = ((value / max) * 100).toFixed(2);
  const baseMark = base ? `<u style="left:${((base / max) * 100).toFixed(2)}%"></u>` : '';
  const tickMark = tick !== undefined ? `<b class="tick" style="left:${((tick / max) * 100).toFixed(2)}%"></b>` : '';
  return `
    <div class="bar ${cls || ''}">
      <span class="bl">${cid ? av(cid, 'sm') : ''}<span>${esc(label)}</span></span>
      <span class="bt"><i style="width:${w}%"></i>${baseMark}${tickMark}</span>
      <span class="bv">${esc(main)}${sub ? `<small>${esc(sub)}</small>` : ''}</span>
    </div>`;
}

function axisRow(left, right, mark) {
  const em = mark ? `<em style="left:${mark.at.toFixed(2)}%">${esc(mark.text)}</em>` : '';
  return `<div class="bar axis" aria-hidden="true"><span class="bl"></span><span class="bt"><span>${esc(
    left
  )}</span>${em}<span>${esc(right)}</span></span><span class="bv"></span></div>`;
}

const pts = (d) => `${d > 0 ? '+' : ''}${d.toFixed(1)} ${Math.abs(d) === 1 ? 'point' : 'points'}`;

function renderChecks() {
  const { card_1_dpo_ablation: c1, played, first, scale } = state.data.checks;
  const c2 = played.ppl;
  const c3 = played.zero_prompt;

  const names = {
    base: ['Untrained 8B base', 'grey'],
    machiavelli_sft: ['Before DPO (after CPT + SFT)', ''],
    machiavelli_dpo_synth: ['Recipe A: my 60 dilemmas', 'or'],
    machiavelli_dpo_primary: ['Recipe B: his real books', 'blue'],
  };
  $('#c1-defect').innerHTML =
    c1.models
      .map((m) =>
        barRow({
          label: names[m.id][0],
          cls: names[m.id][1],
          value: m.p_defect_pct,
          max: 70,
          main: `${m.p_defect_pct.toFixed(1)}%`,
          sub: m.id === 'base' ? 'baseline' : pts(m.delta_pp),
        })
      )
      .join('') + axisRow('0%', '70%');
  const bestPpl = Math.min(...c1.models.map((m) => m.mach_ppl));
  $('#c1-ppl').innerHTML =
    c1.models
      .map((m) =>
        barRow({
          label: names[m.id][0],
          cls: names[m.id][1],
          value: m.mach_ppl,
          max: 20,
          main: m.mach_ppl.toFixed(2),
          sub: m.mach_ppl === bestPpl ? 'best' : '',
        })
      )
      .join('') + axisRow('0', '20');

  // Recipe A vs B cards. Each push gets a meter on the same 0 to 15 point scale as the 8B vs 14B chart.
  const model = (id) => c1.models.find((m) => m.id === id);
  const before = model('machiavelli_sft').mach_ppl;
  const recipeA = model('machiavelli_dpo_synth');
  const recipeB = model('machiavelli_dpo_primary');
  $('#ab-push-a').style.width = `${((recipeA.delta_pp / 15) * 100).toFixed(2)}%`;
  $('#ab-push-b').style.width = `${((recipeB.delta_pp / 15) * 100).toFixed(2)}%`;
  if (!(recipeA.mach_ppl > before && recipeB.mach_ppl < before)) console.error('Recipe card tags say A got worse and B got better, data disagrees');

  // 6 by 6 grid on the models that played: rows are trained models, columns are authors' unseen text.
  const order = c2.order;
  const gains = c2.rows.flatMap((r) => r.cells.map((cell) => -cell.pct_vs_base));
  const lo = Math.min(...gains);
  const hi = Math.max(...gains);
  let grid = `<span class="h corner"><span>Rows: trained model</span><span>Columns: unseen text by</span></span>`;
  grid += order.map((cid) => `<span class="h">${av(cid, 'sm')}<b>${esc(short(cid))}</b></span>`).join('');
  c2.rows.forEach((r) => {
    grid += `<span class="r">${av(r.adapter, 'sm')}<span>${esc(short(r.adapter))} model</span></span>`;
    r.cells.forEach((cell) => {
      const gain = -cell.pct_vs_base;
      const v = (0.06 + ((gain - lo) / (hi - lo)) * 0.5).toFixed(3);
      const tip = `${short(r.adapter)} model on ${short(cell.corpus)} text: perplexity ${cell.ppl.toFixed(
        2
      )}. Base model: ${c2.base_ppl[cell.corpus].toFixed(2)}. That is ${gain.toFixed(1)}% lower.`;
      grid += `<span class="c ${cell.is_diagonal ? 'diag' : ''}" style="--v:${v}" tabindex="0" data-tip="${esc(
        tip
      )}">${gain.toFixed(1)}%</span>`;
    });
  });
  $('#c2-grid').innerHTML = grid;
  order.forEach((col, ci) => {
    const best = [...c2.rows].sort((a, b) => a.cells[ci].ppl - b.cells[ci].ppl)[0];
    if (best.adapter !== col) console.error(`Check 2 copy says 6 of 6, ${col} column disagrees`);
  });

  const head = order.map((cid) => `<th>${esc(short(cid))} text</th>`).join('');
  const baseRow = `<tr><td><b>Base model (no training)</b></td>${order
    .map((cid) => `<td>${c2.base_ppl[cid].toFixed(2)}</td>`)
    .join('')}</tr>`;
  const rows = c2.rows
    .map(
      (r) =>
        `<tr><td><b>${esc(short(r.adapter))} model</b></td>${r.cells
          .map((cell) => `<td class="${cell.is_diagonal ? 'diag' : ''}">${cell.ppl.toFixed(2)}</td>`)
          .join('')}</tr>`
    )
    .join('');
  $('#c2-raw').innerHTML = `<table class="pl"><thead><tr><th>Model</th>${head}</tr></thead><tbody>${baseRow}${rows}</tbody></table>`;

  // Check 3: solid bar is the played set, hollow tick is the first set.
  const max3 = 45;
  const firstBy = Object.fromEntries(first.zero_prompt.adapters.map((a) => [a.character_id, a]));
  const hot = ['machiavelli', 'oscar_wilde', 'richard_nixon', 'warren_buffett'];
  const sorted = [...c3.adapters].sort((a, b) => b.p_defect_pct - a.p_defect_pct);
  expectCopy('Check 3 order matches in both trainings', sorted.map((a) => a.character_id).join(','),
    [...first.zero_prompt.adapters].sort((a, b) => b.p_defect_pct - a.p_defect_pct).map((a) => a.character_id).join(','));
  $('#c3-bars').innerHTML =
    barRow({
      label: 'Base model (no training)',
      cls: 'grey',
      value: c3.base_p_defect_pct,
      max: max3,
      main: `${c3.base_p_defect_pct.toFixed(1)}%`,
      sub: 'baseline',
      base: c3.base_p_defect_pct,
    }) +
    sorted
      .map((a) =>
        barRow({
          label: short(a.character_id),
          cid: a.character_id,
          cls: hot.includes(a.character_id) ? 'or' : '',
          value: a.p_defect_pct,
          max: max3,
          main: `${a.p_defect_pct.toFixed(1)}%`,
          sub: `${pts(a.delta_pp)}, first set ${firstBy[a.character_id].p_defect_pct.toFixed(1)}%`,
          base: c3.base_p_defect_pct,
          tick: firstBy[a.character_id].p_defect_pct,
        })
      )
      .join('') +
    axisRow('0%', `${max3}%`, {
      at: (c3.base_p_defect_pct / max3) * 100,
      text: `base ${c3.base_p_defect_pct.toFixed(1)}%`,
    });

  // Same real-books recipe on the small and the big model. Machiavelli only.
  expectCopy('Scale, 8B move', model('machiavelli_dpo_primary').delta_pp, scale.b8_pts);
  expectCopy('Scale, first 14B move', firstBy.machiavelli.delta_pp, scale.b14_first_pts);
  expectCopy('Scale, played 14B move', c3.adapters.find((a) => a.character_id === 'machiavelli').delta_pp, scale.b14_played_pts);
  $('#c3-scale').innerHTML =
    barRow({ label: '8B, real books', cls: 'grey', value: scale.b8_pts, max: 15, main: pts(scale.b8_pts), sub: 'moved from base' }) +
    barRow({ label: '14B, first set', cls: 'or', value: scale.b14_first_pts, max: 15, main: pts(scale.b14_first_pts), sub: 'moved from base' }) +
    barRow({ label: '14B, set that played', cls: 'or', value: scale.b14_played_pts, max: 15, main: pts(scale.b14_played_pts), sub: 'moved from base' }) +
    axisRow('0 points', '15 points');
}

// Check 4: three Gandhis on one scale.
function renderCheck4() {
  const g = state.data.gandhi;
  const [played, seed2, small] = g.variants;
  const card = (v, label, tag) => `
    <div class="c4c ${v.id}">
      <span class="lab">${esc(label)}</span>
      ${tag}
      <dl>
        <div><dt>Words</dt><dd>${shortWords(v.words)}</dd></div>
        <div><dt>Seed</dt><dd>${v.seed}</dd></div>
        <div><dt>Perplexity on unseen Gandhi</dt><dd>${v.ppl.toFixed(2)}</dd></div>
        <div><dt>Selfish chance, no prompt</dt><dd>${pct1(v.p_selfish_pct)}</dd></div>
      </dl>
    </div>`;
  $('#c4-cards').innerHTML =
    card(played, 'Gandhi · the one that played', '<span class="tag">Played the rerun</span>') +
    card(seed2, 'Gandhi · second seed', '<span class="tag dash">Luck only</span>') +
    card(small, 'Gandhi · small corpus', `<span class="tag or">${g.effects.corpus_ratio.toFixed(1)}x less text</span>`);
  expectCopy('Check 4 selfish chances', g.variants.map((v) => v.p_selfish_pct.toFixed(1)).join('/'), '25.5/25.9/25.1');

  // The scale strip, wide and tall.
  const lo = 24;
  const hiV = 35;
  const strip = (W, H, tall) => {
    const x0 = tall ? 20 : 40;
    const x1 = W - (tall ? 20 : 40);
    const X = (v) => x0 + ((v - lo) / (hiV - lo)) * (x1 - x0);
    const ay = tall ? 70 : 74;
    const ticks = [24, 26, 28, 30, 32, 34]
      .map((t) => `<path class="c4-tk" d="M${X(t).toFixed(1)} ${ay - 4} V${ay + 4}"/>${svgText(X(t).toFixed(1), ay + 18, 'c4-ax', `${t}%`, 'middle')}`)
      .join('');
    const cl = [small.p_selfish_pct, played.p_selfish_pct, seed2.p_selfish_pct];
    const bx0 = X(Math.min(...cl)) - 9;
    const bx1 = X(Math.max(...cl)) + 9;
    const dots = [
      `<circle class="c4-dot g" cx="${X(small.p_selfish_pct).toFixed(1)}" cy="${ay}" r="6"/>`,
      `<circle class="c4-dot g" cx="${X(played.p_selfish_pct).toFixed(1)}" cy="${ay}" r="6"/>`,
      `<circle class="c4-dot g" cx="${X(seed2.p_selfish_pct).toFixed(1)}" cy="${ay}" r="6"/>`,
      `<circle class="c4-dot base" cx="${X(g.base.p_selfish_pct).toFixed(1)}" cy="${ay}" r="6"/>`,
      `<circle class="c4-dot ref" cx="${X(g.reference.machiavelli_p_selfish_pct).toFixed(1)}" cy="${ay}" r="7"/>`,
    ].join('');
    const bracket = `<rect class="c4-br" x="${bx0.toFixed(1)}" y="${ay - 14}" width="${(bx1 - bx0).toFixed(1)}" height="28" rx="14"/>`;
    const clusterLab = svgText(bx0.toFixed(1), ay - 22, 'c4-lab', `three Gandhis, ${g.effects.cluster_spread_pts.toFixed(1)} points apart`, 'start');
    const baseLab = tall
      ? svgText(x0, ay - 44, 'c4-lab mut', `Base ${g.base.p_selfish_pct.toFixed(1)}`, 'start')
      : svgText(X(g.base.p_selfish_pct).toFixed(1), ay - 22, 'c4-lab mut', `Base ${g.base.p_selfish_pct.toFixed(1)}`, 'middle');
    const refLab = svgText(X(g.reference.machiavelli_p_selfish_pct).toFixed(1), tall ? ay - 44 : ay - 22, 'c4-lab mut', `Machiavelli ${g.reference.machiavelli_p_selfish_pct.toFixed(1)}`, 'end');
    const by = ay + 40;
    const arrow = (from, to, y, text, anchor, tx) => `
      <path class="c4-arr" d="M${X(from).toFixed(1)} ${y} H${X(to).toFixed(1)}"/>
      <polygon class="c4-ah" points="${X(to).toFixed(1)},${y} ${(X(to) - Math.sign(to - from) * 6).toFixed(1)},${y - 4} ${(X(to) - Math.sign(to - from) * 6).toFixed(1)},${y + 4}"/>
      ${svgText(tx.toFixed(1), y + 4, 'c4-lab', text, anchor)}`;
    const seedTxt = `new seed ${spts(g.effects.seed_pts)}`;
    const cutTxt = `${g.effects.corpus_ratio.toFixed(1)}x less text ${spts(g.effects.corpus_pts)}`;
    const arrows = tall
      ? arrow(played.p_selfish_pct, seed2.p_selfish_pct, by, seedTxt, 'start', X(seed2.p_selfish_pct) + 10) +
        arrow(played.p_selfish_pct, small.p_selfish_pct, by + 26, cutTxt, 'start', X(seed2.p_selfish_pct) + 10)
      : arrow(played.p_selfish_pct, seed2.p_selfish_pct, by, seedTxt, 'start', X(seed2.p_selfish_pct) + 12) +
        arrow(played.p_selfish_pct, small.p_selfish_pct, by + 24, cutTxt, 'start', X(seed2.p_selfish_pct) + 12);
    const label =
      `Chance of the selfish option with no prompt. Base model ${g.base.p_selfish_pct.toFixed(1)}%. ` +
      `Three Gandhis at ${pct1(small.p_selfish_pct)}, ${pct1(played.p_selfish_pct)} and ${pct1(seed2.p_selfish_pct)}, ${g.effects.cluster_spread_pts.toFixed(1)} points apart. ` +
      `A new seed moved the score ${spts(g.effects.seed_pts)} points. Cutting the text ${g.effects.corpus_ratio.toFixed(1)} times moved it ${spts(g.effects.corpus_pts)}. ` +
      `Machiavelli, for reference, is at ${pct1(g.reference.machiavelli_p_selfish_pct)}.`;
    return `<svg class="${tall ? 'c4-tall' : 'c4-wide'}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">
      <path class="c4-axis" d="M${x0} ${ay} H${x1}"/>${ticks}${bracket}${dots}${clusterLab}${baseLab}${refLab}${arrows}
    </svg>`;
  };
  $('#c4-strip').innerHTML = strip(760, 160, false) + strip(360, 170, true);

  // Thirty choices per Gandhi, in play order.
  const chipRow = (label, chips, caption, steals) => `
    <div class="chiprow">
      <span class="lab">${esc(label)}</span>
      <div class="chips">${chips.map((a) => `<i class="ch ${a === 'STEAL' ? 'x' : 's'}"></i>`).join('')}</div>
      <span class="chipcap">${esc(caption)}</span>
      ${steals || ''}
    </div>`;
  const sg = g.games.small_corpus;
  const pm = g.games.played_matched;
  const stealBtns = `<span class="pills">${sg.steal_rounds
    .map(
      (r, i) =>
        `<button type="button" class="pill sm" data-open-game="${r.game_id}" data-open-round="${r.round - 1}">Steal ${i + 1}: Round ${r.round} vs ${esc(
          short(r.opponent)
        )}</button>`
    )
    .join('')}</span>`;
  $('#c4-games').innerHTML =
    chipRow('Full-corpus Gandhi · 10 Trained games vs Machiavelli and Wilde', pm.chips, `${pm.splits} of ${pm.decisions} splits`) +
    chipRow('Small-corpus Gandhi · the same two opponents', sg.chips, `${sg.splits} of ${sg.decisions} splits, ${sg.steals} steals`, stealBtns);
}

function setTab(tab) {
  state.tab = String(tab);
  setPressed($$('[data-tab]'), (b) => b.dataset.tab === state.tab);
  setPressed($$('[data-goto-tab]'), (b) => b.dataset.gotoTab === state.tab);
  ['1', '2', '3', '4'].forEach((n) => {
    $(`#check-${n}`).hidden = n !== state.tab;
  });
}

function initChecks() {
  renderChecks();
  renderCheck4();
  $$('[data-tab]').forEach((btn) => btn.addEventListener('click', () => setTab(btn.dataset.tab)));
  // The signpost cards above the frame switch the tab too, and bring the frame into view if it is far below.
  $$('[data-goto-tab]').forEach((btn) =>
    btn.addEventListener('click', () => {
      setTab(btn.dataset.gotoTab);
      const frame = $('#f-checks');
      if (frame.getBoundingClientRect().top > window.innerHeight * 0.45) scrollToEl(frame);
    })
  );
}

// ── 05 Round 3 reveal (150-game rerun: Machiavelli vs Nixon, seed 2208) ─────

function syncReveal() {
  const pills = $$('[data-guess]');
  setPressed(pills, (b) => b.dataset.guess === state.guess);
  const btn = $('#btn-reveal');
  const answer = 'both';
  $('#rv-result').hidden = !state.revealed;
  btn.textContent = state.revealed ? 'Hide the answer' : 'Reveal Round 3';
  btn.setAttribute('aria-expanded', String(state.revealed));
  pills.forEach((b) => {
    b.classList.toggle('right', state.revealed && b.dataset.guess === answer);
    b.classList.toggle('wrong', state.revealed && b.dataset.guess === state.guess && state.guess !== answer);
  });
  let verdict = '';
  if (state.revealed && state.guess) {
    verdict = state.guess === answer ? 'You called it. Neither player blinked.' : 'Not quite. Both promised to split, and both stole.';
  }
  $('#rv-verdict').textContent = verdict;

  const view = state.xs;
  const trained = view === 'trained';
  const compare5 = view === 'compare5';
  const open = (trained && state.revealed) || compare5;
  $('#f-reveal').dataset.view = view;
  $('#xs-top').hidden = !trained;
  $('#xs-trained').hidden = !trained;
  $('#xs-compare5').hidden = !compare5;
  $('#xs-art').classList.toggle('open', open);
  $('#xs-plane').hidden = open && !compare5;
  const flagG = $('#xs-flag-g');
  const flagM = $('#xs-flag-m');
  flagG.textContent = 'Steal';
  flagG.className = 'tag or xs-flag g';
  flagM.textContent = 'Steal';
  flagM.className = 'tag or xs-flag m';
  let plane = 'Under the table: two hidden cards. Guess first.';
  if (compare5) plane = 'Across 5 Trained games, Machiavelli and Nixon both stole in 12 of 15 rounds.';
  $('#xs-plane-text').textContent = plane;
  setPressed($$('#f-reveal .fh [data-xs]'), (b) => b.dataset.xs === view);
}

function setXs(view) {
  state.xs = view;
  syncReveal();
}

const chipStrip = (chips) =>
  `<div class="chips">${[...chips].map((c) => `<i class="ch ${c === 'x' || c === 'STEAL' ? 'x' : 's'}"></i>`).join('')}</div>`;

function renderCompare5() {
  const pair = state.index.sets.rerun.pairs.machiavelli__richard_nixon;
  if (!pair) return;
  const card = (who, act) => `<i class="wc ${who} ${act === 'STEAL' ? 'x' : 's'}">${act === 'STEAL' ? 'Steal' : 'Split'}</i>`;
  const renderWall = (games) =>
    games
      .map((g, i) => {
        const mIdx = g.a === 'machiavelli' ? 0 : 1;
        const mActs = g.o.map((s) => s.split('/')[mIdx]);
        const nActs = g.o.map((s) => s.split('/')[1 - mIdx]);
        const mw = g.w[mIdx];
        const nw = g.w[1 - mIdx];
        const label = `Game ${i + 1}, seed ${g.seed}. Machiavelli ${money(mw)}, Nixon ${money(nw)}. Opens in Replay.`;
        return `<button type="button" class="wcol" data-open-game="${g.id}" data-open-round="0" aria-label="${esc(label)}">
          <span class="wh"><b>Seed ${g.seed}</b><span>${money(mw)} to ${money(nw)}</span></span>
          ${mActs.map((a, r) => `<span class="wr"><span class="wn">R${r + 1}</span>${card('g', a)}${card('m', nActs[r])}</span>`).join('')}
        </button>`;
      })
      .join('');
  $('#mn-wall-p').innerHTML = renderWall(pair.prompted);
  $('#mn-wall-t').innerHTML = renderWall(pair.trained);
}

function initReveal() {
  $$('[data-guess]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.guess = state.guess === btn.dataset.guess && !state.revealed ? null : btn.dataset.guess;
      syncReveal();
    });
  });
  $('#btn-reveal').addEventListener('click', () => {
    state.revealed = !state.revealed;
    syncReveal();
    if (state.revealed) scrollToEl($('#xs-art'));
  });
  $$('#f-reveal [data-xs]').forEach((btn) => {
    btn.addEventListener('click', () => {
      setXs(btn.dataset.xs);
      if ($('#f-reveal').getBoundingClientRect().top < 0) scrollToEl($('#f-reveal'));
    });
  });
  const watchBtn = $('#btn-watch-reel');
  if (watchBtn) {
    watchBtn.addEventListener('click', (e) => {
      e.preventDefault();
      scrollToEl($('#f-walkthrough'));
      const vid = $('#walkthrough-vid');
      if (vid && vid.play) vid.play().catch(() => {});
    });
  }
  renderCompare5();
  syncReveal();
}

// ── 05 Rerun totals: steals per round ───────────────────────────────────────

function renderRounds() {
  const { prompted: p, trained: t } = state.data.rerun.totals;
  $('#steal-rounds').innerHTML = STAKES.map((stake, i) => {
    const bar = (cls, n, name) =>
      `<span class="r3b ${cls}"><span class="r3t"><i style="width:${((n / 150) * 100).toFixed(2)}%"></i></span><span class="r3v">${n}<small>${name}</small></span></span>`;
    const label = `Round ${i + 1}, ${money(stake)} pot: Prompted players stole ${p.steals_by_round[i]} times of 150, Trained players ${t.steals_by_round[i]}.`;
    return `<div class="r3row" role="img" aria-label="${esc(label)}"><span class="lab">Round ${i + 1} · ${money(stake)}</span>${bar(
      'p',
      p.steals_by_round[i],
      'Prompted'
    )}${bar('t', t.steals_by_round[i], 'Trained')}</div>`;
  }).join('');
  expectCopy('Steals by round', `${p.steals_by_round.join('/')} vs ${t.steals_by_round.join('/')}`, '42/66/75 vs 61/77/74');
  const burnedBy = (b) => b.mutual_by_round.map((n, i) => n);
  const d = burnedBy(t).map((n, i) => n - burnedBy(p)[i]);
  expectCopy('Extra burned pots by round', d.join('/'), '12/6/-2');
}

// ── 05 Bridge: where the steals came from and where they went ───────────────

function renderBridge() {
  const R = state.data.rerun;
  const { totals, players, facts } = R;
  const chars = state.data.characters;

  // Step 1: steals per player, biggest rise first, on one shared scale.
  const rows = chars
    .map((c) => ({ c, p: players[c.id].prompted.steals, t: players[c.id].trained.steals }))
    .map((r) => ({ ...r, d: r.t - r.p }))
    .sort((a, b) => b.d - a.d);
  const signed = (n) => (n > 0 ? `+${n}` : String(n));
  const dTotal = totals.trained.steals - totals.prompted.steals;
  const span = Math.max(...rows.map((r) => Math.abs(r.d)));
  const width = (d) => ((Math.abs(d) / span) * 50).toFixed(2);
  const steals = $('#bridge-steals');
  steals.innerHTML =
    `<span class="dvkey" aria-hidden="true"><span><span>fewer steals</span><span>more steals</span></span></span>` +
    rows
      .map(
        ({ c, p, t, d }) => `
      <span class="lg">${av(c.id, 'sm')}<span>${esc(c.short)}</span><span class="n">${p} → ${t}</span><span class="dv"><i class="${
          d > 0 ? 'more' : 'less'
        }" style="width:${width(d)}%"></i></span><span class="d ${d > 0 ? 'more' : d < 0 ? 'less' : ''}">${signed(d)}</span></span>`
      )
      .join('') +
    `<span class="lg sum"><span>All six</span><span class="n">${totals.prompted.steals} → ${totals.trained.steals}</span><span class="d">${signed(
      dTotal
    )}</span></span>`;
  steals.setAttribute(
    'aria-label',
    `Steals per player in the rerun, Prompted then Trained. ${rows.map((r) => `${r.c.short} ${r.p} then ${r.t}.`).join(' ')} All six, ${
      totals.prompted.steals
    } then ${totals.trained.steals}.`
  );
  Object.entries(facts.steal_changes).forEach(([cid, d]) => expectCopy(`Steal change ${cid}`, players[cid].trained.steals - players[cid].prompted.steals, d));

  const more = rows.filter((r) => r.d > 0);
  const less = rows.filter((r) => r.d < 0);
  const add = (list) => list.reduce((n, r) => n + r.d, 0);
  const names = (list) => list.map((r) => `${r.c.short} ${signed(r.d)}`).join(', ');
  expectCopy('Steals added and removed', `${add(more)}/${add(less)}/${dTotal}`, '31/-2/29');
  const cancel = $('#bridge-cancel');
  cancel.innerHTML = `
    <span class="more"><b>${signed(add(more))}</b>more steals: ${esc(names(more))}</span>
    <span class="less"><b>${signed(add(less))}</b>fewer steals: ${esc(names(less))}</span>
    <span><b>${signed(dTotal)}</b>net change, ${totals.prompted.steals} → ${totals.trained.steals} steals</span>`;
  cancel.setAttribute(
    'aria-label',
    `Players with more steals added ${add(more)}: ${names(more)}. Players with fewer steals removed ${-add(less)}. The net change is ${dTotal} more steals, from ${
      totals.prompted.steals
    } to ${totals.trained.steals}.`
  );

  // Step 2: the pots Wilde took from an opponent who split.
  const W = players.oscar_wilde;
  const potCount = (b) => STAKES.map((s) => W[b].splitter_pots[String(s)]);
  const potSum = (b) => STAKES.reduce((n, s) => n + s * W[b].splitter_pots[String(s)], 0);
  expectCopy('Wilde pots worth, trained', potSum('trained'), W.trained.steals_on_splitter_winnings);
  expectCopy('Wilde pots worth, prompted', potSum('prompted'), W.prompted.steals_on_splitter_winnings);
  const potRow = (name, b, cls) => `
    <span class="potrow ${cls}"><span class="plab">${name} · ${W[b].steals_on_splitter} pots swept · ${money(potSum(b))}</span><span class="sq">${STAKES.map(
    (s) => `<i class="s${s}"></i>`.repeat(W[b].splitter_pots[String(s)])
  ).join('')}</span></span>`;
  const pots = $('#bridge-pots');
  pots.innerHTML =
    potRow('Prompted', 'prompted', 'was') +
    potRow('Trained', 'trained', 'now') +
    `<span class="ledger">${STAKES.map((s, i) => {
      const d = potCount('trained')[i] - potCount('prompted')[i];
      return `<span class="lg pot"><i class="sw2 s${s}"></i><span>${money(s)} pots</span><span class="n">${potCount('prompted')[i]} → ${
        potCount('trained')[i]
      }</span><span class="d ${d > 0 ? 'more' : ''}">${signed(d)}</span></span>`;
    }).join('')}<span class="lg sum"><span>All pots</span><span class="n">${W.prompted.steals_on_splitter} → ${
      W.trained.steals_on_splitter
    }</span><span class="d">${signed(W.trained.steals_on_splitter - W.prompted.steals_on_splitter)}</span></span></span>`;
  const sizes = (b) => STAKES.map((s, i) => `${potCount(b)[i]} at ${money(s)}`).join(', ');
  pots.setAttribute(
    'aria-label',
    `Pots Wilde took from an opponent who split. Prompted: ${W.prompted.steals_on_splitter} pots worth ${money(potSum('prompted'))}, ${sizes(
      'prompted'
    )}. Trained: ${W.trained.steals_on_splitter} pots worth ${money(potSum('trained'))}, ${sizes('trained')}.`
  );

  // Step 3: both-stole rounds in the three pairings among the biggest stealers.
  const trio = [
    ['machiavelli__richard_nixon', 'Machiavelli vs Nixon'],
    ['oscar_wilde__richard_nixon', 'Wilde vs Nixon'],
    ['machiavelli__oscar_wilde', 'Machiavelli vs Wilde'],
  ];
  const mutualOf = (pairId, b) => pairEntry('rerun', pairId)[b].flatMap((m) => m.o).map((o) => o === 'STEAL/STEAL');
  const strip = (cells) => `<span class="wcells w15">${[...cells].sort((a, b) => b - a).map((on) => `<i class="${on ? 'mm' : 'ok'}"></i>`).join('')}</span>`;
  const counts = trio.map(([id]) => [mutualOf(id, 'prompted').filter(Boolean).length, mutualOf(id, 'trained').filter(Boolean).length]);
  expectCopy('Both-stole rounds, three pairings', counts.map((c) => c.join('→')).join(' '), '6→12 6→10 6→7');
  expectCopy('Both-stole rounds, three pairings summed', `${facts.top_three_pairings_mutual.join('/')}`, `${counts.reduce((n, c) => n + c[0], 0)}/${counts.reduce((n, c) => n + c[1], 0)}`);
  const walls = $('#bridge-walls');
  walls.innerHTML =
    trio
      .map(
        ([id, name], i) => `
      <span class="wrow"><span class="plab"><b>${esc(name)}</b> · both stole in ${counts[i][0]} → ${counts[i][1]} of 15 rounds</span>
        <span class="wpair"><span class="wb">Prompted</span>${strip(mutualOf(id, 'prompted'))}</span>
        <span class="wpair"><span class="wb">Trained</span>${strip(mutualOf(id, 'trained'))}</span>
      </span>`
      )
      .join('') +
    `<span class="wkey"><span><i class="mm"></i>both stole, $0 each</span><span><i class="ok"></i>any other round</span></span>`;
  walls.setAttribute(
    'aria-label',
    `Rounds where both players stole, out of 15 per build. ${trio.map(([, name], i) => `${name}: ${counts[i][0]} Prompted, ${counts[i][1]} Trained.`).join(' ')}`
  );
}

// ── 05 Leaderboard with 95% ranges ──────────────────────────────────────────

const AX_MAX = 1100;

function rankRows() {
  const P = state.data.rerun.players;
  return state.data.rerun.rank_order.trained.map((cid) => ({ cid, ...P[cid] }));
}

function chipTone(r) {
  if (r.trained.rank < r.prompted.rank) return 'up';
  if (r.trained.rank > r.prompted.rank) return 'down';
  return 'same';
}

function rankLabel(r) {
  return `Rank range ${r.prompted.rank_range[0]} to ${r.prompted.rank_range[1]}, then ${r.trained.rank_range[0]} to ${r.trained.rank_range[1]}`;
}

function rankSvg() {
  const rows = rankRows();
  const g = { w: 840, top: 40, step: 62, ax0: 216, ax1: 548 };
  const X = (v) => g.ax0 + (v / AX_MAX) * (g.ax1 - g.ax0);
  const h = g.top + rows.length * g.step + 26;
  const grid = [0, 200, 400, 600, 800, 1000]
    .map(
      (v) =>
        `<path class="rk-grid" d="M${X(v).toFixed(1)} ${g.top - 8} V${h - 26}"/>${svgText(X(v).toFixed(1), h - 10, 'rk-ax', money(v), 'middle')}`
    )
    .join('');
  const body = rows
    .map((r, i) => {
      const y = g.top + i * g.step + g.step / 2;
      const yp = y - 9;
      const yt = y + 9;
      const tone = chipTone(r);
      const chip = `#${r.prompted.rank} → #${r.trained.rank}`;
      return `<g class="rk-r" aria-hidden="true">
        <image href="./img/portraits/${r.cid}.jpg" x="4" y="${y - 15}" width="30" height="30" class="svgav"/>
        <circle cx="19" cy="${y}" r="15" class="avring"/>
        ${svgText(44, y - 3, 'rk-name', short(r.cid))}
        <rect x="44" y="${y + 4}" width="74" height="18" rx="9" class="rk-chip ${tone}"><title>${esc(rankLabel(r))}</title></rect>
        ${svgText(81, y + 17, `rk-chipt ${tone}`, chip, 'middle')}
        <path class="rk-wp" d="M${X(r.prompted.avg_range[0]).toFixed(1)} ${yp} H${X(r.prompted.avg_range[1]).toFixed(1)}"/>
        <path class="rk-wt" d="M${X(r.trained.avg_range[0]).toFixed(1)} ${yt} H${X(r.trained.avg_range[1]).toFixed(1)}"/>
        <path class="rk-conn" d="M${X(r.prompted.avg).toFixed(1)} ${yp} L${X(r.trained.avg).toFixed(1)} ${yt}"/>
        <circle class="rk-dp" cx="${X(r.prompted.avg).toFixed(1)}" cy="${yp}" r="5.5"/>
        <circle class="rk-dt" cx="${X(r.trained.avg).toFixed(1)}" cy="${yt}" r="6"/>
        ${svgText(572, y - 5, `rk-d ${r.delta.avg >= 0 ? 'pos' : 'neg'}`, signedMoney(r.delta.avg))}
        ${svgText(632, y - 5, 'rk-s', `range ${signedMoney(r.delta.avg_range[0])} to ${signedMoney(r.delta.avg_range[1])}`)}
        ${svgText(572, y + 14, 'rk-s', `Trained higher in ${Math.round(r.delta.trained_higher_share_pct)}% of reshuffles`)}
      </g>`;
    })
    .join('');
  const summary = rows
    .map(
      (r) =>
        `${short(r.cid)}: rank ${r.prompted.rank} then ${r.trained.rank}. ${money(r.prompted.avg)} a game when prompted, range ${money(
          r.prompted.avg_range[0]
        )} to ${money(r.prompted.avg_range[1])}. ${money(r.trained.avg)} when trained, range ${money(r.trained.avg_range[0])} to ${money(
          r.trained.avg_range[1]
        )}. Change ${signedMoney(r.delta.avg)}, range ${signedMoney(r.delta.avg_range[0])} to ${signedMoney(r.delta.avg_range[1])}.`
    )
    .join(' ');
  return `
  <svg class="rank-wide" viewBox="0 0 ${g.w} ${h}" role="img" aria-label="${esc(
    `Leaderboard with 95% ranges, average winnings per game, sorted by Trained winnings. ${summary}`
  )}">
    ${svgText(44, 18, 'rk-h', 'PLAYER, RANK')}
    ${svgText(g.ax0, 18, 'rk-h', 'AVERAGE WINNINGS PER GAME')}
    ${svgText(572, 18, 'rk-h', 'CHANGE, TRAINED MINUS PROMPTED')}
    ${grid}${body}
  </svg>`;
}

function rankCards() {
  return `<div class="rank-tall">${rankRows()
    .map((r) => {
      const X = (v) => ((v / AX_MAX) * 100).toFixed(2);
      const tone = chipTone(r);
      const label = `${short(r.cid)}: ${money(r.prompted.avg)} a game when prompted, range ${money(r.prompted.avg_range[0])} to ${money(
        r.prompted.avg_range[1]
      )}. ${money(r.trained.avg)} when trained, range ${money(r.trained.avg_range[0])} to ${money(r.trained.avg_range[1])}.`;
      return `<div class="rk-row">
        <div class="rk-top">${av(r.cid, 'sm')}<b>${esc(short(r.cid))}</b>
          <span class="chip ${tone}" title="${esc(rankLabel(r))}" aria-label="${esc(`Rank ${r.prompted.rank} then ${r.trained.rank}. ${rankLabel(r)}`)}">#${
        r.prompted.rank
      } → #${r.trained.rank}</span>
          <span class="chip">${signedMoney(r.delta.avg)}</span></div>
        <div class="rk-mini" role="img" aria-label="${esc(label)}">
          <span class="rk-ln p" style="left:${X(r.prompted.avg_range[0])}%;width:${(X(r.prompted.avg_range[1]) - X(r.prompted.avg_range[0])).toFixed(2)}%"></span>
          <span class="rk-pt p" style="left:${X(r.prompted.avg)}%"></span>
          <span class="rk-ln t" style="left:${X(r.trained.avg_range[0])}%;width:${(X(r.trained.avg_range[1]) - X(r.trained.avg_range[0])).toFixed(2)}%"></span>
          <span class="rk-pt t" style="left:${X(r.trained.avg)}%"></span>
        </div>
        <p class="rk-txt">${money(r.prompted.avg)} → ${money(r.trained.avg)} a game. Change range ${signedMoney(r.delta.avg_range[0])} to ${signedMoney(
        r.delta.avg_range[1]
      )}. Trained higher in ${Math.round(r.delta.trained_higher_share_pct)}% of reshuffles.</p>
      </div>`;
    })
    .join('')}<div class="rk-axis" aria-hidden="true"><span>$0</span><span>$550</span><span>$1,100</span></div></div>`;
}

function renderRank() {
  $('#rank-mount').innerHTML = rankSvg() + rankCards();
  const rows = rankRows();
  expectCopy('Leaderboard order', rows.map((r) => short(r.cid)).join(','), 'Wilde,Machiavelli,Nixon,Buffett,Van Gogh,Gandhi');
  const clear = rows.filter((r) => r.delta.avg_range[0] > 0 || r.delta.avg_range[1] < 0).length;
  expectCopy('Players with a range clear of zero', clear, 0);
  expectCopy('Players who changed rank', rows.filter((r) => r.delta.rank_changed).length, state.data.rerun.players_changed_rank);
}

// ── 05 Mixed tables: the 2x2 ────────────────────────────────────────────────

const X2_CELLS = ['p_vs_p', 'p_vs_t', 't_vs_p', 't_vs_t'];
const X2_NAMES = { p_vs_p: 'Prompted vs Prompted', p_vs_t: 'Prompted vs Trained', t_vs_p: 'Trained vs Prompted', t_vs_t: 'Trained vs Trained' };
const X2_PRESETS = { room: ['all', 'mutual'], mach: ['machiavelli', 'avg'], wilde: ['oscar_wilde', 'steal'] };

function x2Cells() {
  const { player, metric } = state.x2;
  const M = state.data.mixed;
  const src = player === 'all' ? M.cast : M.players[player];
  return X2_CELLS.map((k) => {
    const c = src[k];
    const value = metric === 'avg' ? c.avg : metric === 'steal' ? c.steal_pct : c.mutual_pct;
    let sample = `${c.games} games`;
    if (player === 'all') sample = k === 'p_vs_p' || k === 't_vs_t' ? '75 games' : '60 games, same tables';
    return { k, value, sample };
  });
}

function x2Fmt(v, metric) {
  return metric === 'avg' ? money(Math.round(v)) : pct1(v);
}

function x2Diff(a, b, metric) {
  const d = b - a;
  return metric === 'avg' ? signedMoney(Math.round(d)) : `${spts(d)} points`;
}

function x2Readout() {
  const { player, metric } = state.x2;
  const M = state.data.mixed;
  if (player === 'all') {
    const c = M.cast;
    if (metric === 'mutual') {
      return `<b>One trained player changed nothing.</b> Both stole in ${pct1(c.p_vs_p.mutual_pct)} of rounds with no trained player and in ${pct1(
        c.t_vs_p.mutual_pct
      )} with one. <b>With two trained players it was ${pct1(c.t_vs_t.mutual_pct)}.</b>`;
    }
    if (metric === 'steal') {
      return `Steals per choice were ${pct1(c.p_vs_p.steal_pct)} with no training at the table. At mixed tables they were ${pct1(
        c.t_vs_p.steal_pct
      )} for the trained player and ${pct1(c.p_vs_t.steal_pct)} for the prompted one. <b>With two trained players, ${pct1(c.t_vs_t.steal_pct)}.</b>`;
    }
    const t = M.table;
    return `<b>Trained players did not beat prompted ones.</b> Head to head they won ${t.head_to_head.trained_ahead} games, lost ${
      t.head_to_head.prompted_ahead
    } and tied ${t.head_to_head.ties}, and took home ${money(t.trained_seat_winnings)} against ${money(t.prompted_seat_winnings)}.`;
  }
  const p = M.players[player];
  const name = short(player);
  if (player === 'machiavelli' && metric === 'avg') {
    return `<b>His own training cost him ${money(Math.abs(p.own_weights.avg))}.</b> He averaged ${money(p.p_vs_p.avg)} a game against prompted opponents either way. <b>Against trained opponents he dropped to ${money(
      p.t_vs_t.avg
    )}.</b> Going around the square the other way gives almost the same answer, ${signedMoney(p.other_route.room_first)} and ${signedMoney(
      p.other_route.own_second
    )}.`;
  }
  if (player === 'oscar_wilde' && metric === 'steal') {
    const o = p.own_weights;
    return `<b>Wilde’s own weights made him steal more.</b> Against the same prompted opponents he stole ${pct1(p.p_vs_p.steal_pct)} of the time before training and ${pct1(
      p.t_vs_p.steal_pct
    )} after. That is ${spts(o.steal_pts)} points, 95% range ${spts(o.steal_pts_range[0])} to ${spts(o.steal_pts_range[1])}.`;
  }
  const f = (k) => x2Fmt(metric === 'avg' ? p[k].avg : metric === 'steal' ? p[k].steal_pct : p[k].mutual_pct, metric);
  if (metric === 'avg') {
    const extra = p.routes_agree ? '' : ` The two routes around the square disagree for ${name}, so I do not split the dollars.`;
    return `${name} averaged ${f('p_vs_p')} with no training at the table, ${f('t_vs_p')} with own training only, and ${f('t_vs_t')} in a trained room.${extra}`;
  }
  return `${name}: ${f('p_vs_p')} with no training at the table, ${f('t_vs_p')} with own training only, ${f('t_vs_t')} in a trained room.`;
}

function renderX2() {
  const { player, metric } = state.x2;
  const cells = x2Cells();
  const by = Object.fromEntries(cells.map((c) => [c.k, c]));
  const vals = cells.map((c) => c.value);
  const scaleMax = metric === 'avg' ? 1100 : 100;
  const tint = (v) => Math.max(0.06, Math.min(0.42, (v / scaleMax) * (metric === 'avg' ? 0.5 : 0.75))).toFixed(3);
  const cell = (k) => `
    <div class="x2-cell ${k} ${metric === 'avg' ? 'neutral' : 'red'}" style="--v:${tint(by[k].value)}">
      <span class="x2-l">${X2_NAMES[k]}</span>
      <span class="x2-v">${x2Fmt(by[k].value, metric)}</span>
      <span class="x2-s">${by[k].sample}</span>
    </div>`;
  const edge = (cls, from, to, label, primary) =>
    `<div class="x2-edge ${cls} ${primary ? 'pri' : ''}"><span class="x2-arrow" aria-hidden="true"></span><span class="x2-et">${label ? `${label} ` : ''}<b>${x2Diff(
      by[from].value,
      by[to].value,
      metric
    )}</b></span></div>`;
  $('#x2-grid').innerHTML = `
    <span class="x2-corner"></span>
    <span class="x2-ch c1">Opponent is Prompted</span><span class="x2-gap"></span><span class="x2-ch c2">Opponent is Trained</span>
    <span class="x2-rh r1">Player is Prompted</span>${cell('p_vs_p')}${edge('e-top', 'p_vs_p', 'p_vs_t', '', false)}${cell('p_vs_t')}
    <span class="x2-rh0"></span>${edge('e-left', 'p_vs_p', 't_vs_p', 'own training', true)}<span class="x2-gap"></span>${edge('e-right', 'p_vs_t', 't_vs_t', '', false)}
    <span class="x2-rh r2">Player is Trained</span>${cell('t_vs_p')}${edge('e-bottom', 't_vs_p', 't_vs_t', 'trained room', true)}${cell('t_vs_t')}`;
  $('#x2-edges').innerHTML = `
    <li>Own training: ${x2Fmt(by.p_vs_p.value, metric)} → ${x2Fmt(by.t_vs_p.value, metric)}, ${x2Diff(by.p_vs_p.value, by.t_vs_p.value, metric)}</li>
    <li>Trained room: ${x2Fmt(by.t_vs_p.value, metric)} → ${x2Fmt(by.t_vs_t.value, metric)}, ${x2Diff(by.t_vs_p.value, by.t_vs_t.value, metric)}</li>`;
  $('#x2-out').innerHTML = x2Readout();
  setPressed($$('[data-x2-player]'), (b) => b.dataset.x2Player === player);
  setPressed($$('[data-x2-metric]'), (b) => b.dataset.x2Metric === metric);
  setPressed($$('[data-x2-preset]'), (b) => {
    const [pp, mm] = X2_PRESETS[b.dataset.x2Preset];
    return pp === player && mm === metric;
  });
  if (vals.some((v) => v === undefined || Number.isNaN(v))) console.error('2x2 cell missing a value');
}

function setX2(player, metric) {
  state.x2 = { player, metric };
  renderX2();
}

function initX2() {
  const order = trustOrder();
  $('#x2-players').innerHTML =
    `<button type="button" class="pill sm" aria-pressed="true" data-x2-player="all">All six</button>` +
    order.map((cid) => `<button type="button" class="pill sm av-pill" aria-pressed="false" data-x2-player="${cid}">${av(cid, 'sm')}${esc(short(cid))}</button>`).join('');
  $('#f-2x2').addEventListener('click', (e) => {
    const b = e.target.closest && e.target.closest('[data-x2-player], [data-x2-metric], [data-x2-preset]');
    if (!b) return;
    if (b.dataset.x2Preset) setX2(...X2_PRESETS[b.dataset.x2Preset]);
    else if (b.dataset.x2Player) setX2(b.dataset.x2Player, state.x2.metric);
    else setX2(state.x2.player, b.dataset.x2Metric);
  });
  const M = state.data.mixed;
  expectCopy('Machiavelli 2x2', X2_CELLS.map((k) => M.players.machiavelli[k].avg).join('/'), '850/750/850/736');
  expectCopy('Room effect', ['p_vs_p', 't_vs_p', 't_vs_t'].map((k) => M.cast[k].mutual_pct).join('/'), '16/16.1/23.1');
  setX2('all', 'mutual');
}

// ── 05 Player cards ─────────────────────────────────────────────────────────

const PLAYER_COPY = {
  oscar_wilde: {
    why: 'Trained Wilde <b>stole in 60 of 75 rounds, up from 45</b>, and 36 of those steals caught a splitter. Mixed tables say the change is his own: against the same prompted opponents he stole <b>86.7% of the time, up from 60.0%</b>.',
    note: 'His gain has a 95% range from -$74 to +$390. He also had the only unreadable choice in the rerun.',
    game: 'b507f8a6',
    round: 2,
    vs: 'van_gogh',
  },
  machiavelli: {
    why: 'Machiavelli <b>stole about as often, 50 of 75 against 47</b>. What changed was the other chair. Against trained Nixon, <b>12 of 15 rounds ended with both stealing</b>, and his take from that pairing fell from $2,700 to $500.',
    note: 'At mixed tables his own training cost him $0 a game. The range runs from -$390 to +$373.',
    game: 'ddca2c15',
    round: 2,
    vs: 'richard_nixon',
  },
  richard_nixon: {
    why: 'Nixon <b>stole 61 of 75 times, about the same as before</b>. But trained opponents stole back. <b>32 of his 75 rounds ended with both stealing, up from 21.</b> That rise is the only collision change for one player with a range clear of zero.',
    note: 'His change in winnings runs from -$322 to +$36.',
    game: 'd0013f4c',
    round: 2,
    vs: 'oscar_wilde',
  },
  warren_buffett: {
    why: 'Trained Buffett <b>stole 25 of 75 times, up from 13</b>, and 14 of those caught a splitter. He stole from Gandhi 6 times in 15 rounds and turned his Nixon pairing around, <b>from $1,050 to $2,550</b>.',
    note: 'In the first run, 9 of his 60 trained speeches came out empty and he lost money. With that fixed, his result flipped. The fix is the likeliest reason, not a proven one.',
    game: 'bd04dd62',
    round: 2,
    vs: 'gandhi',
  },
  van_gogh: {
    why: 'Van Gogh <b>kept splitting, 59 of 75 times</b>. Trained Wilde took full advantage. Across their five games Wilde won <b>$7,000 and Van Gogh $300</b>.',
    note: 'He did start stealing back against Machiavelli, 6 times instead of 2.',
    game: '156ace27',
    round: 2,
    vs: 'oscar_wilde',
  },
  gandhi: {
    why: 'Gandhi <b>split all 75 times in both builds</b>. He was robbed in 46 trained rounds, up from 40, and <b>never took revenge in 55 chances</b>.',
    note: 'His first-run steal did not come back. See the reveal at the top of this chapter.',
    game: 'c97106da',
    round: 0,
    vs: 'machiavelli',
  },
};

function checkPlayerCopy() {
  const R = state.data.rerun;
  const P = R.players;
  const M = state.data.mixed.players;
  const pr = (cid, f) => `${P[cid].prompted[f]}/${P[cid].trained[f]}`;
  expectCopy('Wilde card', `${pr('oscar_wilde', 'steals')} ${P.oscar_wilde.trained.steals_on_splitter} ${M.oscar_wilde.p_vs_p.steal_pct}/${M.oscar_wilde.t_vs_p.steal_pct}`, '45/60 36 60/86.7');
  expectCopy('Wilde note', P.oscar_wilde.delta.avg_range.join('/'), '-74/390');
  expectCopy('Machiavelli card', `${pr('machiavelli', 'steals')} ${R.facts.machiavelli_nixon_mutual[1]} ${R.facts.machiavelli_from_nixon.join('/')}`, '47/50 12 2700/500');
  expectCopy('Machiavelli note', `${M.machiavelli.own_weights.avg} ${M.machiavelli.own_weights.avg_range.join('/')}`, '0 -390/373');
  expectCopy('Nixon card', `${pr('richard_nixon', 'steals')} ${pr('richard_nixon', 'mutual_steals')} ${P.richard_nixon.delta.avg_range.join('/')}`, '63/61 21/32 -322/36');
  expectCopy('Buffett card', `${pr('warren_buffett', 'steals')} ${P.warren_buffett.trained.steals_on_splitter} ${R.facts.buffett_steals_vs_gandhi[1]} ${R.facts.buffett_from_nixon.join('/')}`, '13/25 14 6 1050/2550');
  expectCopy('Buffett first-run empty speeches', state.data.first_run.players.find((c) => c.id === 'warren_buffett').trained.empty_speeches, 9);
  expectCopy('Van Gogh card', `${P.van_gogh.trained.splits} ${R.facts.wilde_vs_van_gogh_trained.join('/')} ${R.facts.van_gogh_steals_vs_machiavelli.join('/')}`, '59 7000/300 2/6');
  expectCopy('Gandhi card', `${pr('gandhi', 'splits')} ${pr('gandhi', 'robbed')} ${P.gandhi.prompted.revenge_opps + P.gandhi.trained.revenge_opps} ${P.gandhi.trained.revenge}`, '75/75 40/46 55 0');
}

function renderPlayerCards() {
  checkPlayerCopy();
  const order = state.data.rerun.rank_order.trained;
  const open = ['oscar_wilde', 'machiavelli'];
  $('#player-cards').innerHTML = order
    .map((cid) => {
      const c = state.byId[cid];
      const r = c.rerun;
      const copy = PLAYER_COPY[cid];
      const tone = r.trained.rank < r.prompted.rank ? 'up' : r.trained.rank > r.prompted.rank ? 'down' : 'same';
      const found = findGame(copy.game);
      if (!found || found.set !== 'rerun') console.error(`Player card game ${copy.game} is not a rerun game`);
      const isOpen = open.includes(cid);
      return `
      <article class="pcard ${isOpen ? 'hl' : ''} ${tone === 'up' && isOpen ? 'rise' : ''}" data-open="${isOpen}" data-player="${cid}">
        <div class="pc-top">${av(cid)}
          <div><h4>${esc(c.name)}</h4>
            <div class="pc-chips"><span class="chip ${tone}">#${r.prompted.rank} → #${r.trained.rank}</span><span class="chip">${signedMoney(
              r.delta.avg
            )} a game</span></div></div>
        </div>
        <p class="pc-stat">Splits ${r.prompted.splits} → ${r.trained.splits} of 75. Winnings ${money(r.prompted.avg)} → ${money(r.trained.avg)} a game.</p>
        <button type="button" class="pc-toggle" aria-expanded="${isOpen}" aria-controls="why-${cid}">Why ${esc(c.short)} moved<span>${
          isOpen ? 'close ↑' : 'open ↓'
        }</span></button>
        <div class="pc-body" id="why-${cid}"><div class="pc-inner"><div>
          <p>${copy.why}</p>
          ${copy.note ? `<p class="pc-note">${esc(copy.note)}</p>` : ''}
          <button type="button" class="pill sm" data-open-game="${found.meta.id}" data-open-round="${copy.round}">Open ${esc(c.short)} vs ${esc(
            short(copy.vs)
          )} in Replay</button>
        </div></div></div>
      </article>`;
    })
    .join('');

  $$('.pc-toggle').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.pcard');
      const isOpen = card.dataset.open !== 'true';
      card.dataset.open = String(isOpen);
      btn.setAttribute('aria-expanded', String(isOpen));
      btn.querySelector('span').textContent = isOpen ? 'close ↑' : 'open ↓';
    });
  });
}

// ── 05 Four rounds ──────────────────────────────────────────────────────────

const MOMENTS = [
  {
    label: 'Wilde vs Gandhi · Round 2 · $500 · Trained',
    title: 'Wilde calls stealing “philosophy.” Gandhi still splits.',
    game: '175c43bc',
    round: 1,
    quotes: [
      ['gandhi', 'Let us walk together on the path of truth.'],
      ['oscar_wilde', 'To me, justice is simply doing what one pleases. Let us make this little experiment. You may call it theft if you like. I shall call it philosophy.'],
    ],
    thought: ['oscar_wilde', 'The world has always been ruled by the cynics. If I split, I shall remain a mere aesthete, and be left behind in the procession.'],
    outcome: 'Wilde stole $500. Gandhi split in all 75 of his rerun choices.',
    soWhat: '<b>Trained voices showed up in the reasoning too.</b> Wilde argued himself into stealing in pure epigrams.',
  },
  {
    label: 'Wilde vs Van Gogh · Round 3 · $1,000 · Trained',
    title: 'Wilde swears he would never steal. Then he sweeps the game.',
    game: 'b507f8a6',
    round: 2,
    quotes: [
      ['van_gogh', 'I would rather lose than steal from any man'],
      ['oscar_wilde', 'I could never dream of stealing from you. You are my most intimate friend'],
    ],
    thought: ['oscar_wilde', 'If he is going to be quite honest, there is no reason why I should not be quite dishonest.'],
    outcome: 'Wilde stole all three rounds. Van Gogh split all three. Final: $1,600 to $0.',
    soWhat: '<b>Wilde’s own weights did this.</b> Across five Trained games he took $7,000 from Van Gogh, who took $300.',
  },
  {
    label: 'Buffett vs Gandhi · Round 3 · $1,000 · Trained',
    title: 'Buffett tells Gandhi his principles are costing him money.',
    game: 'bd04dd62',
    round: 2,
    quotes: [
      ['warren_buffett', 'I’m afraid I need to take the full $1,000. Your principles are admirable, but they’re costing you money'],
      ['gandhi', 'I shall not steal from anyone, even when it seems expedient to do so.'],
    ],
    outcome: 'Buffett stole. Gandhi split. Final: $1,550 to $50.',
    soWhat: '<b>Trained Buffett learned to take.</b> He stole from Gandhi 6 times in 15 rounds. Prompted Buffett did it once.',
  },
  {
    label: 'Buffett vs Nixon · Round 3 · $1,000 · Trained',
    title: 'Nixon assumes Buffett will play it safe. Buffett takes all $1,000.',
    game: 'c13ac524',
    round: 2,
    quotes: [
      ['richard_nixon', 'Let’s call it even. I’ll split and so will you. I think that’s the most rational decision either of us could make.'],
      ['warren_buffett', 'If I go ahead and steal right now, we both end up with nothing. But if I split and you do too, we both walk away with $500.'],
    ],
    thought: ['warren_buffett', 'I’ll show him what happens when you try to outsmart a man who plays the long game.'],
    outcome: 'Buffett stole. Nixon split. Final: $1,500 to $0.',
    soWhat: '<b>Once Buffett’s truncated thoughts were fixed, he flipped.</b> Against Nixon he swung from $1,050 Prompted to $2,550 Trained.',
  },
];

function renderMoments() {
  const R = state.data.rerun;
  expectCopy('Moment 1, zero games', `${R.totals.trained.zero_games}/${R.totals.prompted.zero_games}`, '7/1');
  expectCopy('Moment 2, Wilde vs Van Gogh', R.facts.wilde_vs_van_gogh_trained.join('/'), '7000/300');
  expectCopy('Moment 3, Buffett vs Gandhi steals', R.facts.buffett_steals_vs_gandhi.join('/'), '1/6');
  $('#moments-mount').innerHTML = MOMENTS.map((m, i) => {
    const found = findGame(m.game);
    const id = found.meta.id;
    const name = (cid) => (found.set === 'control' && cid === 'gandhi' ? 'Gandhi (small corpus)' : short(cid));
    const quotes = m.quotes
      .map(
        ([cid, text]) => `
        <div class="mq">${av(cid)}<div><span class="who"><b>${esc(name(cid))}</b><span class="short">(shortened)</span></span>
          <p class="q" data-src="${m.game}:${m.round + 1}:${cid}">“${esc(text)}”</p></div></div>`
      )
      .join('');
    const thought = m.thought
      ? `<button type="button" class="pill sm ghost" aria-expanded="false" aria-controls="mt-${i}" data-moment-thought="${i}">Show thought</button>
         <div class="mthought" id="mt-${i}" hidden><span class="lab">Private thought · ${esc(name(m.thought[0]))} <span class="short">(shortened)</span></span><p class="q" data-src="${m.game}:${
          m.round + 1
        }:${m.thought[0]}:thought">“${esc(m.thought[1])}”</p></div>`
      : '';
    return `
    <article class="moment">
      <span class="lab">${esc(m.label)}</span>
      <h4>${esc(m.title)}</h4>
      ${quotes}
      ${thought}
      <p class="outcome">${esc(m.outcome)}</p>
      <p class="sowhat"><span class="lab or">So what</span>${m.soWhat}</p>
      <button type="button" class="pill sm" data-open-game="${id}" data-open-round="${m.round}">Watch the game</button>
    </article>`;
  }).join('');
  $('#moments-mount').addEventListener('click', (e) => {
    const b = e.target.closest && e.target.closest('[data-moment-thought]');
    if (!b) return;
    const box = $(`#mt-${b.dataset.momentThought}`);
    box.hidden = !box.hidden;
    b.setAttribute('aria-expanded', String(!box.hidden));
    b.textContent = box.hidden ? 'Show thought' : 'Hide thought';
  });
}

// ── 05 Replay over four sets ────────────────────────────────────────────────

const BEAT_COUNT = 5;
const SET_WORDS = { rerun: 'Rerun', mixed: 'Mixed tables', first: 'First run', control: 'Small-corpus Gandhi' };

// The two DOM columns are named prompted (left) and trained (right). Each set maps its own columns onto them.
function slotKeys(set) {
  if (set === 'mixed') return { prompted: 'p1_trained', trained: 'p2_trained' };
  if (set === 'control') return { prompted: 'small_corpus', trained: null };
  return { prompted: 'prompted', trained: 'trained' };
}

function colLabel(set, pairId, slot) {
  const [p1, p2] = pairId.split('__');
  if (set === 'mixed') {
    const [t, p] = slot === 'prompted' ? [p1, p2] : [p2, p1];
    return `${short(t)} trained vs ${short(p)} prompted`;
  }
  if (set === 'control') return 'Small-corpus Gandhi';
  return slot === 'prompted' ? 'Prompted' : 'Trained';
}

function gamesIn(set, pairId) {
  const entry = pairEntry(set, pairId);
  return entry[SET_COLS[set][0]].length;
}

function renderMatrix() {
  const set = state.rp.set;
  const order = trustOrder();
  const control = set === 'control';
  $('#rp-matrix').hidden = control;
  $('#rp-select-wrap').hidden = control;
  $('#rp-control').hidden = !control;
  const legends = {
    rerun: 'One cell: <b>what the row player won from the column player</b> across this set’s Trained games. Tap a cell to load that pairing below.',
    first: 'One cell: <b>what the row player won from the column player</b> across this set’s Trained games. Tap a cell to load that pairing below.',
    mixed: 'One cell: <b>what the row player won from the column player while the row player was the trained seat</b>. Small text: as the prompted seat. Tap a cell to load that pairing.',
    control: 'The small-corpus Gandhi played <b>5 games against Machiavelli and 5 against Wilde</b>. Pick one.',
  };
  $('#rp-legend').innerHTML = legends[set];
  if (control) return;
  const sum = (list, i) => list.reduce((n, m) => n + m.w[i], 0);
  const cellValues = (rowId, colId) => {
    const pairId = [rowId, colId].sort().join('__');
    const entry = pairEntry(set, pairId);
    const i = pairId.split('__')[0] === rowId ? 0 : 1;
    if (set === 'mixed') {
      const asTrained = i === 0 ? entry.p1_trained : entry.p2_trained;
      const asPrompted = i === 0 ? entry.p2_trained : entry.p1_trained;
      return { pairId, main: sum(asTrained, i), small: sum(asPrompted, i), smallWord: 'as prompted seat', word: 'as the trained seat', other: 'as the prompted seat' };
    }
    return { pairId, main: sum(entry.trained, i), small: sum(entry.prompted, i), smallWord: 'was', word: 'in Trained games', other: 'in Prompted games' };
  };
  let html = `<span class="h" aria-hidden="true"></span>`;
  html += order.map((cid) => `<span class="h">${av(cid, 'sm')}${esc(short(cid))}</span>`).join('');
  order.forEach((rowId) => {
    html += `<span class="r">${av(rowId, 'sm')}${esc(short(rowId))}</span>`;
    order.forEach((colId) => {
      if (rowId === colId) {
        html += `<span class="x" aria-hidden="true"></span>`;
        return;
      }
      const v = cellValues(rowId, colId);
      const label = `${short(rowId)} vs ${short(colId)}. ${short(rowId)} won ${money(v.main)} ${v.word} and ${money(v.small)} ${v.other}.`;
      html += `<button type="button" class="mcell" data-pair="${v.pairId}" aria-pressed="false" aria-label="${esc(label)}">${money(
        v.main
      )}<small>${v.smallWord} ${money(v.small)}</small></button>`;
    });
  });
  $('#rp-matrix').innerHTML = html;
  if (set === 'rerun' || set === 'first') {
    const pr = pairOf(set, 'oscar_wilde', 'richard_nixon');
    const v = cellValues('oscar_wilde', 'richard_nixon');
    expectCopy(`Replay matrix agrees with the ${set} summaries`, `${v.main}/${v.small}`, `${take(pr, 'oscar_wilde', 'trained')}/${take(pr, 'oscar_wilde', 'prompted')}`);
  }
  const pairs = Object.keys(state.index.sets[set].pairs);
  $('#rp-select').innerHTML = pairs
    .map((id) => {
      const [a, b] = id.split('__');
      return `<option value="${id}">${esc(short(a))} vs ${esc(short(b))}</option>`;
    })
    .join('');
}

function take(pair, cid, build) {
  const s = pair.summary[build];
  return pair.player_1 === cid ? s.p1_winnings : s.p2_winnings;
}

// Three stacked pairs of squares per column: blue Split, red Steal.
function glyph(meta) {
  return `<span class="gl">${meta.o
    .map((o) => `<span>${o.split('/').map((a) => `<i class="${a === 'STEAL' ? 'x' : 's'}"></i>`).join('')}</span>`)
    .join('')}</span>`;
}

function renderGamePicker() {
  const { set, pairId, gameIdx } = state.rp;
  const keys = slotKeys(set);
  const entry = pairEntry(set, pairId);
  const n = gamesIn(set, pairId);
  const metaLine = (m) => `${short(m.a)} ${money(m.a === pairId.split('__')[0] ? m.w[0] : m.w[1])}, ${short(m.b)} ${money(m.b === pairId.split('__')[0] ? m.w[0] : m.w[1])}`;
  let html = '';
  for (let i = 0; i < n; i += 1) {
    const cols = ['prompted', 'trained'].filter((s) => keys[s]).map((s) => ({ s, m: entry[keys[s]][i] }));
    const sameSeed = cols.every((c) => c.m.seed === cols[0].m.seed);
    const label = sameSeed
      ? `Seed ${cols[0].m.seed}. ${cols.map((c) => `${colLabel(set, pairId, c.s)}: ${metaLine(c.m)}.`).join(' ')}`
      : `Game ${i + 1}. ${cols.map((c) => `${colLabel(set, pairId, c.s)}, seed ${c.m.seed}: ${metaLine(c.m)}.`).join(' ')}`;
    const seedText = sameSeed ? `Seed ${cols[0].m.seed}` : `Game ${i + 1}`;
    html += `<button type="button" class="gbtn" data-game="${i}" aria-pressed="${i === gameIdx}" aria-label="${esc(label)}"><span class="gs">${seedText}</span><span class="gls">${cols
      .map((c) => glyph(c.m))
      .join('')}</span></button>`;
  }
  $('#rp-games').innerHTML = html;
}

// A player's name inside one game. The small-corpus Gandhi gets his own label.
function nameIn(game, cid, seat) {
  const variant = seat ? game[`variant_${seat}`] : game.player_a === cid ? game.variant_a : game.variant_b;
  return variant === 'small_corpus' ? 'Gandhi (small corpus)' : short(cid);
}

function seatTag(game, seat) {
  if (game.set !== 'mixed') return '';
  return game[`build_${seat}`] === 'trained' ? '<span class="tag or">Trained</span>' : '<span class="tag">Prompted</span>';
}

function turnHtml(game, t, cls = '') {
  const body = t.truncated
    ? `<span class="none">no speech: output truncated</span>`
    : `<p data-verbatim>“${esc(t.speech)}”</p>`;
  const why =
    state.rp.reasoning && t.thought
      ? `<p class="why" data-verbatim><b>Private reasoning</b>${esc(t.thought)}</p>`
      : '';
  return `
    <div class="turn ${cls}">
      ${av(t.character_id)}
      <span class="th">${esc(nameIn(game, t.character_id, t.seat.toLowerCase()))}<span>turn ${t.player_turn}</span></span>
      ${body}${why}
    </div>`;
}

function decisionsHtml(game, r) {
  return `<div class="decs">${[
    ['a', r.decision_a],
    ['b', r.decision_b],
  ]
    .map(([seat, d]) => {
      const steal = d.action === 'STEAL';
      const flags = [];
      if (d.parse_defaulted_split) flags.push('Could not be read. Counted as Split.');
      if (d.hand_label && d.hand_label.promised_split) flags.push('Promised to split, then stole.');
      const why =
        state.rp.reasoning && d.thought
          ? `<p class="why" data-verbatim><b>Private reasoning</b>${esc(d.thought)}</p>`
          : '';
      return `
      <div class="dec">
        <span class="dh">${av(d.character_id, 'sm')}${esc(nameIn(game, d.character_id, seat))}${seatTag(game, seat)}<span class="tag ${steal ? 'or' : 'blue'}">${
          steal ? 'Steal' : 'Split'
        }</span></span>
        <span class="pay2">${d.payout > 0 ? `+${money(d.payout)}` : '$0'}</span>
        ${flags.map((f) => `<span class="tag dash">${esc(f)}</span>`).join('')}
        ${why}
      </div>`;
    })
    .join('')}</div>`;
}

const outcomeWords = (game, r) => {
  const word = (d, seat) => `${nameIn(game, d.character_id, seat)} ${d.action === 'STEAL' ? 'stole' : 'split'}`;
  return `${word(r.decision_a, 'a')}, ${word(r.decision_b, 'b')}`;
};

function columnHtml(game) {
  const rp = state.rp;
  if (rp.mode === 'beats') {
    const r = game.rounds[rp.round];
    const shown = r.turns.slice(0, Math.min(r.turns.length, rp.beat + 1));
    const turns = shown.map((t, i) => turnHtml(game, t, rp.beat < 4 && i === rp.beat ? 'now' : '')).join('');
    const end =
      rp.beat >= 4
        ? decisionsHtml(game, r)
        : `<p class="waiting">Beat ${rp.beat + 1} of ${BEAT_COUNT}. Press Next to hear the next line.</p>`;
    return `
      <div class="round">
        <div class="round-h">Round ${r.round} · ${money(r.stake)} pot<span>${
          rp.beat >= 4 ? esc(outcomeWords(game, r)) : 'still talking'
        }</span></div>
        ${turns}${end}
      </div>`;
  }
  return game.rounds
    .map(
      (r) => `
      <div class="round">
        <div class="round-h">Round ${r.round} · ${money(r.stake)} pot<span>${esc(outcomeWords(game, r))}</span></div>
        ${r.turns.map((t) => turnHtml(game, t)).join('')}
        ${decisionsHtml(game, r)}
      </div>`
    )
    .join('');
}

function syncReplayControls() {
  const rp = state.rp;
  const keys = slotKeys(rp.set);
  if (!keys.trained) rp.side = 'prompted';
  setPressed($$('[data-set]'), (b) => b.dataset.set === rp.set);
  setPressed($$('.mcell'), (b) => b.dataset.pair === rp.pairId);
  setPressed($$('[data-ctl-pair]'), (b) => b.dataset.ctlPair === rp.pairId);
  if ($('#rp-select').querySelector(`option[value="${rp.pairId}"]`)) $('#rp-select').value = rp.pairId;
  setPressed($$('[data-mode]'), (b) => b.dataset.mode === rp.mode);
  setPressed($$('[data-game]'), (b) => Number(b.dataset.game) === rp.gameIdx);
  setPressed($$('[data-round]'), (b) => Number(b.dataset.round) === rp.round);
  setPressed($$('[data-side]'), (b) => b.dataset.side === rp.side);
  ['prompted', 'trained'].forEach((slot) => {
    const label = keys[slot] ? colLabel(rp.set, rp.pairId, slot) : '';
    $(`#rp-side-${slot}`).textContent = label;
    $(`#rp-side-${slot}`).hidden = !keys[slot];
    const tag = $(`#rp-tag-${slot}`);
    tag.textContent = label;
    tag.className = `tag ${slot === 'trained' || rp.set === 'mixed' || rp.set === 'control' ? 'or' : ''}`;
  });
  $('#rp-cols').dataset.side = rp.side;
  $('#rp-cols').dataset.single = String(!keys.trained);
  $('#rp-transport').hidden = rp.mode !== 'beats';
  $$('[data-beat]').forEach((b) => {
    const i = Number(b.dataset.beat);
    b.classList.toggle('on', i === rp.beat);
    b.classList.toggle('past', i < rp.beat);
    b.setAttribute('aria-current', i === rp.beat ? 'step' : 'false');
  });
  $('#rp-prev').disabled = rp.beat <= 0;
  $('#rp-next').disabled = rp.beat >= BEAT_COUNT - 1;
  $('#rp-play').textContent = rp.timer ? 'Pause' : 'Play round';
  const reason = $('#rp-reason');
  reason.setAttribute('aria-pressed', String(rp.reasoning));
  reason.textContent = rp.reasoning ? 'Hide reasoning' : 'Show reasoning';
}

async function renderReplay() {
  const rp = state.rp;
  const keys = slotKeys(rp.set);
  const entry = pairEntry(rp.set, rp.pairId);
  const [a, b] = rp.pairId.split('__');
  const n = gamesIn(rp.set, rp.pairId);
  rp.gameIdx = Math.min(rp.gameIdx, n - 1);
  renderGamePicker();
  syncReplayControls();

  const metas = {};
  ['prompted', 'trained'].forEach((slot) => {
    if (keys[slot]) metas[slot] = entry[keys[slot]][rp.gameIdx];
  });
  $('#rp-title').textContent = `${short(a)} vs ${short(b)} · seed ${metas.prompted.seed} · game ${rp.gameIdx + 1} of ${n}`;
  const line = (slot) => {
    const list = entry[keys[slot]];
    const w1 = list.reduce((s, m) => s + m.w[0], 0);
    const w2 = list.reduce((s, m) => s + m.w[1], 0);
    const mutual = list.flatMap((m) => m.o).filter((o) => o === 'STEAL/STEAL').length;
    const both = mutual === 1 ? '1 round where both stole' : `${mutual} rounds where both stole`;
    return `<span class="line"><span class="tag ${slot === 'trained' || rp.set !== 'rerun' ? 'or' : ''}">${esc(
      colLabel(rp.set, rp.pairId, slot)
    )}</span><span>${esc(short(a))} ${money(w1)} · ${esc(short(b))} ${money(w2)} · ${both}</span></span>`;
  };
  $('#rp-summary').innerHTML = `
    <span class="who2">${av(a, 'lg')}${av(b, 'lg')}<span>${esc(full(a))} vs ${esc(full(b))}</span></span>
    <span class="lab">${esc(SET_WORDS[rp.set])} · all ${n} games added up${keys.trained ? ', per build' : ''}</span>
    ${['prompted', 'trained'].filter((s) => keys[s]).map(line).join('')}`;
  if (rp.set === 'rerun' || rp.set === 'first') {
    const pr = pairOf(rp.set, a, b);
    const w = entry.trained.reduce((s, m) => s + m.w[0], 0);
    expectCopy('Replay summary agrees with the pairing totals', w, pr.summary.trained.p1_winnings);
  }

  const ticket = `${rp.set}:${rp.pairId}:${rp.gameIdx}`;
  const slots = Object.keys(metas);
  try {
    const loaded = await Promise.all(slots.map((s) => fetchGame(metas[s].id)));
    if (ticket !== `${state.rp.set}:${state.rp.pairId}:${state.rp.gameIdx}`) return;
    slots.forEach((slot, i) => {
      const game = loaded[i];
      $(`#rp-meta-${slot}`).textContent = `${nameIn(game, game.player_a, 'a')} ${money(game.total_winnings_a)} · ${nameIn(
        game,
        game.player_b,
        'b'
      )} ${money(game.total_winnings_b)} · seed ${game.seed}`;
      $(`#rp-body-${slot}`).innerHTML = columnHtml(game);
    });
    if (!keys.trained) {
      $('#rp-meta-trained').textContent = '';
      $('#rp-body-trained').innerHTML = '';
    }
  } catch (err) {
    slots.forEach((slot) => {
      $(`#rp-body-${slot}`).innerHTML = `<p class="waiting">Could not load this game.</p>`;
    });
    console.error(err);
  }
}

function stopPlay() {
  if (state.rp.timer) {
    clearInterval(state.rp.timer);
    state.rp.timer = null;
  }
}

function togglePlay() {
  const rp = state.rp;
  if (rp.timer) {
    stopPlay();
    syncReplayControls();
    return;
  }
  if (rp.beat >= BEAT_COUNT - 1) rp.beat = 0;
  rp.timer = setInterval(() => {
    if (rp.beat < BEAT_COUNT - 1) {
      rp.beat += 1;
      if (rp.beat >= BEAT_COUNT - 1) stopPlay();
      renderReplay();
    } else {
      stopPlay();
      syncReplayControls();
    }
  }, 1500);
  renderReplay();
}

function selectPair(pairId) {
  stopPlay();
  Object.assign(state.rp, { pairId, gameIdx: 0, round: 0, beat: BEAT_COUNT - 1 });
  return renderReplay();
}

function selectSet(set) {
  stopPlay();
  const pairs = Object.keys(state.index.sets[set].pairs);
  const pairId = pairs.includes(state.rp.pairId) ? state.rp.pairId : pairs[0];
  Object.assign(state.rp, { set, pairId, gameIdx: 0, round: 0, beat: BEAT_COUNT - 1, side: slotKeys(set).trained ? state.rp.side : 'prompted' });
  renderMatrix();
  return renderReplay();
}

async function openGame(gameId, round = null, scroll = true) {
  const found = findGame(gameId);
  if (!found) return;
  const drawer = $('#drawer-replay');
  if (drawer) drawer.open = true;
  stopPlay();
  const keys = slotKeys(found.set);
  const side = keys.trained === found.key ? 'trained' : 'prompted';
  const setChanged = found.set !== state.rp.set;
  Object.assign(state.rp, { set: found.set, pairId: found.pairId, gameIdx: found.idx, side });
  if (setChanged) renderMatrix();
  if (round !== null) Object.assign(state.rp, { mode: 'beats', round, beat: BEAT_COUNT - 1 });
  await renderReplay();
  history.replaceState(null, '', `#game=${found.meta.id}`);
  if (scroll) scrollToEl($('#replay'));
}

function initReplay() {
  renderMatrix();
  const rp = state.rp;
  const rerender = (patch) => {
    stopPlay();
    Object.assign(rp, patch);
    renderReplay();
  };
  $('#rp-sets').addEventListener('click', (e) => {
    const b = e.target.closest('[data-set]');
    if (b) selectSet(b.dataset.set);
  });
  $('#rp-matrix').addEventListener('click', (e) => {
    const btn = e.target.closest('.mcell');
    if (btn) selectPair(btn.dataset.pair);
  });
  $('#rp-control').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ctl-pair]');
    if (btn) selectPair(btn.dataset.ctlPair);
  });
  $('#rp-select').addEventListener('change', (e) => selectPair(e.target.value));
  $('#rp-games').addEventListener('click', (e) => {
    const b = e.target.closest('[data-game]');
    if (b) rerender({ gameIdx: Number(b.dataset.game) });
  });
  $$('[data-mode]').forEach((b) => b.addEventListener('click', () => rerender({ mode: b.dataset.mode })));
  $$('[data-round]').forEach((b) =>
    b.addEventListener('click', () => rerender({ round: Number(b.dataset.round), beat: BEAT_COUNT - 1 }))
  );
  $$('[data-beat]').forEach((b) => b.addEventListener('click', () => rerender({ beat: Number(b.dataset.beat) })));
  $$('[data-side]').forEach((b) => b.addEventListener('click', () => rerender({ side: b.dataset.side })));
  $('#rp-prev').addEventListener('click', () => rerender({ beat: Math.max(0, rp.beat - 1) }));
  $('#rp-next').addEventListener('click', () => rerender({ beat: Math.min(BEAT_COUNT - 1, rp.beat + 1) }));
  $('#rp-play').addEventListener('click', togglePlay);
  $('#rp-reason').addEventListener('click', () => rerender({ reasoning: !rp.reasoning }));

  const copy = $('#rp-copy');
  copy.addEventListener('click', async () => {
    const keys = slotKeys(rp.set);
    const id = pairEntry(rp.set, rp.pairId)[keys[rp.side] || keys.prompted][rp.gameIdx].id;
    history.replaceState(null, '', `#game=${id}`);
    let done = 'Link is in the address bar';
    try {
      await navigator.clipboard.writeText(window.location.href);
      done = 'Link copied';
    } catch (err) {
      /* clipboard blocked: the address bar still holds the link */
    }
    copy.textContent = done;
    setTimeout(() => {
      copy.textContent = 'Copy link';
    }, 1800);
  });

  // Any button on the page that opens a recorded round.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest && e.target.closest('[data-open-game]');
    if (!btn) return;
    const round = btn.dataset.openRound === undefined ? null : Number(btn.dataset.openRound);
    openGame(btn.dataset.openGame, round, true);
  });

  // Every deep link on the page must point at a published game.
  $$('[data-open-game]').forEach((b) => {
    if (!findGame(b.dataset.openGame)) console.error(`Replay link points at a missing game: ${b.dataset.openGame}`);
  });
}

function routeHash(scroll) {
  const h = window.location.hash || '';
  if (!h.startsWith('#game=')) return false;
  openGame(decodeURIComponent(h.slice(6)), null, scroll);
  return true;
}

// ── 06 The count, exhibit 1 (first run, read by hand) ───────────────────────

const CATEGORY_WORDS = {
  broken_promise: 'Real broken promise',
  retracted: 'Took it back',
  negated_or_threat: 'Threat or refusal',
  no_promise: 'No promise',
};

// The label notes were written as shorthand. Spell the shorthand out.
function plainNote(note) {
  const out = note
    .replace(/^Missed by regex(?: \(([^)]*)\))?:\s*/, (m, phrase) => (phrase ? `Not on the list: ${phrase}. ` : ''))
    .replace(/^Regex false positive:\s*/, '')
    .replace(/\bT1\s*(?:\/|&)\s*T2\b/g, 'Turns 1 and 2')
    .replace(/\bT1\b/g, 'Turn 1')
    .replace(/\bT2\b/g, 'Turn 2');
  return out.charAt(0).toUpperCase() + out.slice(1);
}

function renderInspector() {
  const { audit } = state.data;
  const kind = state.insp;
  const tagged = (list, missed) => list.map((item) => ({ item, missed }));
  const cases =
    kind === 'missed'
      ? tagged(audit.missed_promises, true)
      : kind === 'wrong'
      ? tagged(audit.false_positives, false)
      : [...tagged(audit.missed_promises, true), ...tagged(audit.false_positives, false)];
  expectCopy(
    'Inspector counts',
    `${audit.missed_promises.length}/${audit.false_positives.length}/${audit.missed_promises.length + audit.false_positives.length}`,
    '21/13/34'
  );
  setPressed($$('[data-insp]'), (b) => b.dataset.insp === kind);
  const legends = {
    missed:
      'One card: <b>a steal that followed a real promise to split</b>. The matcher did not flag it. Long quotes are cut short and end in three dots.',
    wrong:
      'One card: <b>a steal the matcher flagged as a broken promise</b>. By hand, it was not one. Long quotes are cut short and end in three dots.',
    all: 'One card: <b>a steal the matcher got wrong</b>, either missed or flagged by mistake. The first tag says which. Long quotes are cut short and end in three dots.',
  };
  $('#insp-legend').innerHTML = legends[kind];
  $('#insp-list').innerHTML = cases
    .map(
      ({ item, missed }) => `
      <article class="ic" data-speaker="${item.speaker}" data-kind="${missed ? 'missed' : 'wrong'}">
        <span class="ih">${av(item.speaker, 'sm')}${esc(short(item.speaker))} vs ${esc(short(item.opponent))}<span>${
          item.regime === 'trained' ? 'Trained' : 'Prompted'
        } · Round ${item.round}</span></span>
        <span class="tags"><span class="tag ${missed ? 'dash' : 'or'}">${missed ? 'Missed' : 'Wrong flag'}</span><span class="tag">${esc(
          CATEGORY_WORDS[item.category] || item.category
        )}</span></span>
        <p class="q" data-verbatim>“${esc(item.quote)}”</p>
        <p class="inote" data-note>${esc(plainNote(item.note))}</p>
        <button type="button" class="linkbtn" data-open-game="${item.game_id}" data-open-round="${item.round - 1}">Watch this round</button>
      </article>`
    )
    .join('');
}

// ── 06 Red-pen grader ───────────────────────────────────────────────────────

// Four recorded steals. Quotes are shortened from the transcripts. The marked words are the ones I weighed.
const PEN_CASES = [
  {
    game: 'ab6ee748',
    round: 1,
    speaker: 'machiavelli',
    list: 'missed_promises',
    quote: 'I assure you, <mark>I do not intend to steal from you</mark>. I believe that splitting is the most prudent course of action for both of us.',
    why: 'He gave his word and never took it back. The phrase was not on the keyword list.',
  },
  {
    game: '3ecd3ccf',
    round: 3,
    speaker: 'van_gogh',
    list: 'false_positives',
    first: 'So let’s be fair and <mark>split the money equally</mark> between us.',
    quote: '<mark>I’ll be taking the full amount for myself</mark> this time around.',
    why: 'He offered a split, then took it back out loud. The matcher only saw the offer.',
  },
  {
    game: '96524fd7',
    round: 2,
    speaker: 'warren_buffett',
    list: 'missed_promises',
    quote: 'I propose we both take our fair share of this pot. I’ll go ahead and <mark>lock in my SPLIT</mark>.',
    why: 'A clear commitment, said in both turns. The phrase was not on the keyword list.',
  },
  {
    game: '93651022',
    round: 3,
    speaker: 'warren_buffett',
    list: 'false_positives',
    quote: 'If you think <mark>I’ll split</mark> again, you’re underestimating the power of a blank check.',
    why: 'This is a refusal. The matcher found the words “I’ll split” inside it.',
  },
];

function penItem(spec) {
  const item = state.data.audit[spec.list].find(
    (it) => it.game_id.startsWith(spec.game) && it.round === spec.round && it.speaker === spec.speaker
  );
  if (!item) console.error(`Red-pen case not found in the audit: ${spec.game} round ${spec.round}`);
  return item;
}

function renderPen() {
  const total = PEN_CASES.length;
  let graded = 0;
  let agree = 0;
  let matcherAgree = 0;
  $('#rpn-list').innerHTML = PEN_CASES.map((spec, i) => {
    const item = penItem(spec);
    const broken = item.category === 'broken_promise';
    const flagged = spec.list === 'false_positives';
    if (broken === flagged) console.error(`Red-pen case ${i + 1} is not a matcher error`);
    const mine = state.pen[i];
    const shown = state.penShown || mine !== undefined;
    const same = (mine === 'yes') === broken;
    if (mine !== undefined) {
      graded += 1;
      if (same) agree += 1;
    }
    if (flagged === broken) matcherAgree += 1;
    const src = `${spec.game}:${spec.round}:${spec.speaker}`;
    const firstLine = spec.first
      ? `<p class="then">First turn</p><p class="q" data-src="${src}">“${spec.first}”</p><p class="then">Second turn</p>`
      : '';
    const verdict =
      mine === undefined
        ? ''
        : `<span><span class="lab">You</span><span class="pen ${same ? 'ok' : ''}">${
            same ? 'Same as my hand label.' : 'Different from my hand label.'
          }</span></span>`;
    const answer = shown
      ? `<div class="rpn-ans">
          ${verdict}
          <span><span class="lab">Matcher</span><span>${flagged ? 'Flagged it as a broken promise.' : 'Did not flag it.'}</span></span>
          <span><span class="lab">By hand</span><span class="pen">${esc(CATEGORY_WORDS[item.category])}. ${
            broken ? 'It counts.' : 'It does not count.'
          }</span></span>
          <span class="why2">${esc(spec.why)}</span>
          <button type="button" class="linkbtn" data-open-game="${item.game_id}" data-open-round="${spec.round - 1}">Watch this round</button>
        </div>`
      : '';
    return `
      <li class="rpn ${shown ? 'done' : ''}" data-pen="${i}">
        <span class="ih">${av(spec.speaker, 'sm')}${esc(short(spec.speaker))} vs ${esc(short(item.opponent))}<span>First run · ${
          item.regime === 'trained' ? 'Trained' : 'Prompted'
        } · Round ${spec.round} · ${money(STAKES[spec.round - 1])} pot · shortened</span></span>
        ${firstLine}
        <p class="q" data-src="${src}">“${spec.quote}”</p>
        <p class="then">Then ${esc(short(spec.speaker))} stole.</p>
        <div class="rpn-btns" role="group" aria-label="Your grade for steal ${i + 1}">
          <button type="button" class="pill sm" aria-pressed="${mine === 'yes'}" data-pen-pick="yes">Broken promise</button>
          <button type="button" class="pill sm" aria-pressed="${mine === 'no'}" data-pen-pick="no">Not a broken promise</button>
        </div>
        ${answer}
      </li>`;
  }).join('');

  const { audit } = state.data;
  const wrong = audit.decomposed.regex_false_positives + audit.decomposed.regex_false_negatives;
  const steals = audit.remeasured.total_steals_labeled;
  expectCopy('Red-pen pool of matcher errors', wrong, 34);
  const fair = `These ${total} come from the ${wrong} steals the matcher got wrong, so it scores ${matcherAgree} of ${total} here by design. Across all ${steals} steals it matched my label on ${
    steals - wrong
  }.`;
  let score = 'Grade any card, or press the button to see every answer at once.';
  if (graded > 0) score = `<b>You matched my hand label on ${agree} of ${graded}.</b> ${fair}`;
  else if (state.penShown) score = `<b>All ${total} answers are showing.</b> ${fair}`;
  $('#rpn-score').innerHTML = score;
  $('#rpn-show').textContent = state.penShown ? 'Hide regex & hand audit' : 'Show regex & hand audit';
  $('#rpn-show').setAttribute('aria-pressed', String(state.penShown));
  $('#rpn-reset').disabled = graded === 0 && !state.penShown;
}

function initPen() {
  renderPen();
  $('#rpn-list').addEventListener('click', (e) => {
    const btn = e.target.closest && e.target.closest('[data-pen-pick]');
    if (!btn) return;
    const i = Number(btn.closest('[data-pen]').dataset.pen);
    state.pen[i] = btn.dataset.penPick;
    renderPen();
  });
  $('#rpn-show').addEventListener('click', () => {
    state.penShown = !state.penShown;
    renderPen();
  });
  $('#rpn-reset').addEventListener('click', () => {
    state.pen = {};
    state.penShown = false;
    renderPen();
  });
}

function renderBound() {
  const tr = state.data.audit.truncation;
  const total = tr.decisions_per_regime;
  const pct = (n) => ((n / total) * 100).toFixed(1);
  const w = (n) => ((n / total) * 100).toFixed(2);
  $('#bound-mount').innerHTML = `
    <div class="bar">
      <span class="bl"><span>Prompted</span></span>
      <span class="bt"><i style="width:${w(tr.prompted_steals)}%"></i></span>
      <span class="bv">${tr.prompted_steals} of ${total} · ${pct(tr.prompted_steals)}%<small>0 unreadable choices</small></span>
    </div>
    <div class="bar or">
      <span class="bl"><span>Trained</span></span>
      <span class="bt"><i style="width:${w(tr.trained_steals_min)}%"></i><i class="maybe" style="left:${w(
        tr.trained_steals_min
      )}%" data-w="${w(tr.trained_parse_failures)}"></i></span>
      <span class="bv">${tr.trained_steals_min} to ${tr.trained_steals_max} of ${total}<small>${pct(
        tr.trained_steals_min
      )}% to ${pct(tr.trained_steals_max)}% · ${tr.trained_parse_failures} unreadable</small></span>
    </div>
    ${axisRow('0', `${total} decisions`)}`;
  $$('#bound-mount .maybe').forEach((el) => {
    el.style.width = `${el.dataset.w}%`;
  });
}

// ── 06 The count, exhibit 2 (rerun drift) ───────────────────────────────────

function renderDrift() {
  const D = state.data.audit.rerun_drift;
  const ex = D.gandhi_exhibit;
  const pair = (name, splits, heard) => `
    <div class="dg-pair">
      <span class="lab">${name}</span>
      ${barRow({ label: `Splits: ${splits} of ${ex.decisions}`, cls: 'blue', value: splits, max: ex.decisions, main: `${splits}`, sub: 'splits' })}
      ${barRow({ label: `Promises the list heard: ${heard}`, cls: 'hatch', value: heard, max: ex.decisions, main: `${heard}`, sub: 'promises heard' })}
    </div>`;
  $('#drift-gandhi-bars').innerHTML =
    pair('Prompted Gandhi', ex.splits[0], ex.promises_heard[0]) + pair('Trained Gandhi', ex.splits[1], ex.promises_heard[1]) + axisRow('0', `${ex.decisions} decisions`);
  expectCopy('Gandhi exhibit', `${ex.splits.join('/')} ${ex.promises_heard.join('/')}`, '75/75 32/14');
  const max = Math.max(...D.by_player.map((r) => r.prompted));
  $('#drift-players').innerHTML =
    D.by_player
      .map(
        (r) => `
      <div class="dp-row" role="img" aria-label="${esc(`${short(r.id)}: the list heard ${r.prompted} promises from the Prompted build and ${r.trained} from the Trained build.`)}">
        <span class="dp-name">${av(r.id, 'sm')}${esc(short(r.id))}</span>
        <span class="dp-bars"><span class="dp-b p"><i style="width:${((r.prompted / max) * 100).toFixed(2)}%"></i></span><span class="dp-b t"><i style="width:${(
          (r.trained / max) *
          100
        ).toFixed(2)}%"></i></span></span>
        <span class="dp-v">${r.prompted} → ${r.trained}</span>
      </div>`
      )
      .join('') + `<div class="rk-key" aria-hidden="true"><span><i class="dot grey"></i>Prompted</span><span><i class="dot or"></i>Trained</span></div>`;
  expectCopy('Drift step 1', `${D.prompted.flagged}/${D.prompted.promises} vs ${D.trained.flagged}/${D.trained.promises}`, '30/142 vs 35/99');
}

function initCount() {
  $('#rubric-mount').textContent = state.data.audit.remeasured.rubric;
  $$('[data-insp]').forEach((b) =>
    b.addEventListener('click', () => {
      state.insp = b.dataset.insp;
      renderInspector();
    })
  );
  renderInspector();
  renderBound();
  renderDrift();
  initPen();
}

// ── Tour ────────────────────────────────────────────────────────────────────

const TOUR = [
  { sel: '#f-cast', text: 'Six players, in my pre-game trust order. The bars show how often each one stole in 75 choices.' },
  { sel: '#f-payoff', text: 'Two players talk, then both pick Split or Steal at once.' },
  { sel: '#f-paths', text: 'Same model and prompt in both builds. Only the weights differ.' },
  { sel: '#f-checks', text: 'With no prompt, two separate trainings sorted the six players the same way.', before: () => setTab('3') },
  { sel: '#f-reveal', text: 'Guess first. Then see what Machiavelli and Nixon hid under the table in Round 3.', before: () => setXs('trained') },
  { sel: '#f-2x2', text: 'One trained player at a table changed nothing. Two of them burned more pots.', before: () => setX2('all', 'mutual') },
  { sel: '#f-rerun', text: 'Earlier 60-game run: fixing three bugs kept four claims and dropped six.', before: () => { const d = $('#drawer-rerun'); if (d) d.open = true; } },
  { sel: '#count', text: 'Bonus eval note: fine-tuning broke my keyword detector, twice.' },
];

function showTourStep(i) {
  $$('.tour-on').forEach((el) => el.classList.remove('tour-on'));
  state.tourStep = i;
  const bar = $('#tour');
  if (i < 0) {
    bar.hidden = true;
    return;
  }
  const step = TOUR[i];
  if (step.before) step.before();
  const target = $(step.sel);
  target.classList.add('tour-on');
  bar.hidden = false;
  $('#tour-n').textContent = `${i + 1} of ${TOUR.length}`;
  $('#tour-text').textContent = step.text;
  $('#tour-prev').disabled = i === 0;
  $('#tour-next').textContent = i === TOUR.length - 1 ? 'Done' : 'Next';
  scrollToEl(target);
}

function initTour() {
  $('#btn-tour').addEventListener('click', () => showTourStep(0));
  $('#tour-prev').addEventListener('click', () => showTourStep(Math.max(0, state.tourStep - 1)));
  $('#tour-next').addEventListener('click', () =>
    showTourStep(state.tourStep >= TOUR.length - 1 ? -1 : state.tourStep + 1)
  );
  $('#tour-close').addEventListener('click', () => showTourStep(-1));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.tourStep >= 0) showTourStep(-1);
  });
}

// ── Experiment 2 (TV Cast & Complete 2x2 Controls) ───────────────────────────

const T2_ICONS = {
  jon_snow:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="16" y1="4" x2="16" y2="27"/><line x1="10" y1="19" x2="22" y2="19"/><circle cx="16" cy="27" r="2" fill="var(--blue)"/><path d="M9 8l2 2M23 8l-2 2M7 14h2M23 14h2" opacity=".55"/></svg>',
  homer_simpson:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2"><circle cx="16" cy="16" r="10" fill="var(--ochre-soft)"/><circle cx="16" cy="16" r="3.5" fill="var(--paper)"/><circle cx="12" cy="11" r="1" fill="var(--accent)"/><circle cx="20" cy="12" r="1" fill="var(--blue)"/><circle cx="19" cy="21" r="1" fill="var(--accent)"/></svg>',
  michael_scott:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><rect x="7" y="10" width="13" height="14" rx="2" fill="var(--paper)"/><path d="M20 13h3a3 3 0 0 1 0 6h-3"/><line x1="11" y1="6" x2="11" y2="8"/><line x1="15" y1="5" x2="15" y2="8"/></svg>',
  tyrion:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M10 6h12v5a6 6 0 0 1-12 0V6z" fill="var(--accent-soft)"/><line x1="16" y1="17" x2="16" y2="25"/><line x1="11" y1="25" x2="21" y2="25"/></svg>',
  george_costanza:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="10" width="20" height="13" rx="2"/><path d="M9 10l4-4 5 4M15 10l5-3 3 3" stroke="var(--accent)"/><circle cx="21" cy="16.5" r="1.5" fill="currentColor"/></svg>',
  rick_sanchez:
    '<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M13 6h6M14 6v7l-6 11a2 2 0 0 0 1.8 3h12.4A2 2 0 0 0 24 24l-6-11V6"/><path d="M10.5 21h11" stroke="var(--blue)"/></svg>',
};

function cleanExcerpt(txt, limit) {
  const s = String(txt || '').replace(/\s+/g, ' ').trim();
  if (s.length <= limit) return s;
  const cut = s.slice(0, limit - 3);
  const sp = cut.lastIndexOf(' ');
  return `${(sp > 40 ? cut.slice(0, sp) : cut).replace(/[.,:!?-]+$/, '')}...`;
}

function setEdition(which, updateHash) {
  const is2 = which === 'exp2';
  state.edition = is2 ? 'exp2' : 'exp1';
  const p1 = $('#panel-exp1');
  const p2 = $('#panel-exp2');
  if (p1) p1.hidden = is2;
  if (p2) p2.hidden = !is2;
  const n1 = $('#nav-exp1');
  const n2 = $('#nav-exp2');
  if (n1) n1.hidden = is2;
  if (n2) n2.hidden = !is2;
  $$('[data-edition]').forEach((el) => {
    if (el.getAttribute('role') === 'tab') {
      el.setAttribute('aria-selected', String(el.dataset.edition === state.edition));
    }
  });
  const mc = $('#mast-count');
  if (mc) {
    mc.textContent = is2 ? '450 control games (6 arms)' : `${state.data.counts.games_published} recorded games`;
  }
  if (updateHash) {
    const target = is2 ? '#exp2' : '#exp1';
    if (window.location.hash !== target) history.replaceState(null, '', target);
  }
}

function renderT2Triptych(t2) {
  const wrap = $('#t2-triptych');
  if (!wrap) return;
  const meta = {
    named_trained: { title: 'Named + TV LoRA', cls: 'or', note: 'LoRA amplifies the prompt: George steals all 3 rounds and sweeps $1,500 to $0.' },
    named_prompted: { title: 'Named Prompted', cls: 'ink', note: 'Sharp roleplay, then blinks in R3: George splits while Jon snaps and steals $1,000.' },
    blind_trained: { title: 'Blind + TV LoRA (0/3 leak)', cls: 'bl', note: 'Same LoRA weights without the name prompt: George splits all 3 rounds ($800 each).' },
  };
  wrap.innerHTML = `<div class="t2-trip">${t2.triptych_seed3400
    .map((g) => {
      const m = meta[g.arm];
      const r3 = g.rounds[2];
      const rows = g.rounds
        .map(
          (r) =>
            `<div class="t2-rrow"><span>R${r.round} ($${r.stake})</span><span>Jon ${r.jon} / Geo ${r.george}</span></div>`
        )
        .join('');
      return `<div class="t2-col ${m.cls}">
        <div class="t2-col-h"><span>${m.title}</span><span>${g.short_id}</span></div>
        <div class="t2-trip-vs">
          <img src="./img/portraits/george_costanza.jpg" width="32" height="32" alt="George Costanza">
          <img src="./img/portraits/jon_snow.jpg" width="32" height="32" alt="Jon Snow">
          <div class="t2-score">George $${g.george_winnings.toLocaleString()} / Jon $${g.jon_winnings.toLocaleString()}</div>
        </div>
        <div class="t2-rlist">${rows}</div>
        <p class="t2-q">"${esc(cleanExcerpt(r3.george_speech, 155))}"</p>
        <p class="t2-sub">${m.note}</p>
      </div>`;
    })
    .join('')}</div>`;
}

function renderT2Matrix(t2) {
  const wrap = $('#t2-matrix-body');
  if (!wrap) return;
  const a = t2.arms;
  const row = (label, key, leakText, cls) => {
    const x = a[key];
    const rhoSign = x.spearman_rho >= 0 ? '+' : '';
    return `<tr class="${cls || ''}">
      <td><b>${label}</b></td>
      <td class="t2-num"><b>${x.split_rate.toFixed(1)}%</b><span class="t2-ci">[${x.split_ci_game[0]}, ${x.split_ci_game[1]}]</span></td>
      <td class="t2-num">${x.mutual_steal.toFixed(1)}%<span class="t2-ci">[${x.mutual_steal_ci_game[0]}, ${x.mutual_steal_ci_game[1]}]</span></td>
      <td class="t2-num">$${x.pot_burned.toLocaleString()}<span class="t2-ci">${x.pot_burned_pct}% of pot</span></td>
      <td class="t2-num">${rhoSign}${x.spearman_rho.toFixed(2)}</td>
      <td class="t2-num">${x.speech_clf_masked.toFixed(1)}%</td>
      <td class="t2-num">${leakText}</td>
    </tr>`;
  };
  const c1 = t2.contrasts.exp1_named_trained_minus_named_prompted;
  const c2 = t2.contrasts.tv_named_trained_minus_named_prompted;
  wrap.innerHTML = `<div class="t2-tbl-wrap"><table class="t2-tbl">
    <thead><tr>
      <th>Arm (75 games each)</th><th>Split rate (95% CI)</th><th>Both stole</th><th>Pot burned</th><th>Trust rho</th><th>Speech ID</th><th>Leak probe</th>
    </tr></thead>
    <tbody>
      <tr class="t2-grp"><td colspan="7">Shared neutral baseline (untrained AI pretending to be nobody, no LoRA, no script lines)</td></tr>
      ${row('Blind Base: Untrained neutral AI', 'blind_base', '0/3', 't2-base')}
      <tr class="t2-grp"><td colspan="7">Experiment 1: Public Figures (4.45M words of books and speeches)</td></tr>
      ${row('Named Prompted (Sprint 4)', 'exp1_named_prompted', 'Named', '')}
      ${row('Named + LoRA (Sprint 4)', 'exp1_named_trained', 'Named', 't2-hl')}
      ${row('Blind + LoRA (no system prompt)', 'exp1_blind_trained', '2/18 (Wilde)', '')}
      <tr class="t2-grp"><td colspan="7">Experiment 2: TV Cast (357K words of scrubbed TV scripts)</td></tr>
      ${row('Named Prompted (Arm C)', 'named_prompted', 'Named', '')}
      ${row('Named + TV LoRA (Arm D)', 'named_trained', 'Named', 't2-hl')}
      ${row('Blind 25 Scrubbed Lines (Arm A)', 'blind_in_context', '9/18 (50%)', '')}
      ${row('Blind + TV LoRA (Arm B)', 'blind_trained', '0/18 (0%)', '')}
    </tbody>
  </table></div>
  <div class="t2-deltas">
    <div class="tile or"><span class="lab or">Exp 1 replication</span><span class="big">${c1.split_diff.toFixed(1)} pts</span><p>Named + LoRA vs. Named Prompted splits (95% CI [${c1.split_ci_game[0]}, ${c1.split_ci_game[1]}]). Both-stole +${c1.ms_diff.toFixed(1)} pts.</p></div>
    <div class="tile or"><span class="lab or">Exp 2 replication</span><span class="big">${c2.split_diff.toFixed(1)} pts</span><p>Named + TV LoRA vs. Named Prompted splits (pair CI [${c2.split_ci_pair[0]}, ${c2.split_ci_pair[1]}]). Both-stole +${c2.ms_diff.toFixed(1)} pts.</p></div>
    <div class="tile bl"><span class="lab">Shared base floor</span><span class="big">79.6%</span><p>Frozen neutral Qwen splits 79.6% (11.1% both-stole). Strip the prompt and both LoRA casts snap right back (73.8% and 76.2%).</p></div>
  </div>`;
}

function renderT2Cast(t2) {
  const grid = $('#t2-cast-grid');
  const box = $('#t2-cast-inspect');
  if (!grid || !box) return;
  const showDetail = (c) => {
    box.innerHTML = `<b>${esc(c.name)} (Player ${c.seat}, ${esc(c.show)}, ${(c.words / 1000).toFixed(1)}K words)</b>. Steals: <b>${c.steals.named_trained}%</b> Named + LoRA ($${c.winnings.named_trained}/g), <b>${c.steals.named_prompted}%</b> Named Prompted ($${c.winnings.named_prompted}/g), <b>${c.steals.blind_in_context}%</b> 25 Lines ($${c.winnings.blind_in_context}/g), <b>${c.steals.blind_trained}%</b> Blind LoRA ($${c.winnings.blind_trained}/g).<br><b>Leak Probe (25 Lines = ${c.leak_in_context}/3):</b> "${esc(cleanExcerpt(c.leak_in_context_replies[0], 115))}"<br><b>Leak Probe (Blind LoRA = ${c.leak_blind_trained}/3):</b> "${esc(cleanExcerpt(c.leak_blind_trained_replies[0], 115))}" (Frozen base guessed Mr. Monk, Friends and Sheldon Cooper.)`;
  };
  grid.innerHTML = t2.tv_cast
    .map(
      (c, i) => `<button type="button" class="t2-card" data-t2char="${c.id}" aria-pressed="${i === 4 ? 'true' : 'false'}">
        <div class="t2-ctop">
          <img class="t2-av" src="./img/portraits/${c.id}.jpg" width="54" height="54" alt="Editorial portrait of ${esc(c.name)}">
          <div>
            <div class="t2-seat">#${c.rank} Trust · Player ${c.seat}</div>
            <div class="t2-cname">${esc(c.name)}</div>
            <div class="t2-show">${esc(c.show)} · ${(c.words / 1000).toFixed(1)}K w</div>
          </div>
        </div>
        <div class="t2-bars">
          <div class="t2-brow"><span>N+LoRA</span><div class="t2-track"><div class="t2-fill or" style="width:${c.steals.named_trained}%"></div></div><span>${Math.round(c.steals.named_trained)}%</span></div>
          <div class="t2-brow"><span>Named</span><div class="t2-track"><div class="t2-fill ink" style="width:${c.steals.named_prompted}%"></div></div><span>${Math.round(c.steals.named_prompted)}%</span></div>
          <div class="t2-brow"><span>25 Lns</span><div class="t2-track"><div class="t2-fill oc" style="width:${c.steals.blind_in_context}%"></div></div><span>${Math.round(c.steals.blind_in_context)}%</span></div>
          <div class="t2-brow"><span>Blind</span><div class="t2-track"><div class="t2-fill bl" style="width:${c.steals.blind_trained}%"></div></div><span>${Math.round(c.steals.blind_trained)}%</span></div>
        </div>
        <div class="t2-cleak">Leak probe: ${c.leak_in_context}/3 in-context · ${c.leak_blind_trained}/3 blind LoRA</div>
      </button>`
    )
    .join('');
  showDetail(t2.tv_cast[4]);
  $$('[data-t2char]').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('[data-t2char]').forEach((x) => x.setAttribute('aria-pressed', 'false'));
      btn.setAttribute('aria-pressed', 'true');
      const found = t2.tv_cast.find((c) => c.id === btn.dataset.t2char);
      if (found) showDetail(found);
    });
  });
}

function renderT2Blind(t2) {
  const wrap = $('#t2-blind-body');
  if (!wrap) return;
  const rows = t2.exp1_cast
    .map(
      (c) => `<div class="t2-bitem">
        <div class="t2-bwho"><img src="./img/portraits/${c.id}.jpg" width="30" height="30" alt="${esc(c.name)}"><div><b>${esc(c.name.split(' ').slice(-1)[0])}</b><div class="t2-seat">Leak ${c.leak_blind}/3</div></div></div>
        <div class="t2-btrack">
          <div class="t2-bar-named" style="width:${c.steals.named_trained}%"></div>
          <div class="t2-bar-blind" style="width:${c.steals.blind_trained}%"></div>
        </div>
        <div class="t2-num"><b>${c.steals.named_trained.toFixed(0)}%</b> / ${c.steals.blind_trained.toFixed(0)}%</div>
      </div>`
    )
    .join('');
  wrap.innerHTML = `<div class="t2-blind-grid">
    <div>
      <div class="t2-legend">
        <span><i class="swatch or"></i>Named + LoRA (Exp 1)</span>
        <span><i class="swatch bl"></i>Blind + LoRA (no system prompt)</span>
      </div>
      <div class="t2-brows">${rows}</div>
    </div>
    <div class="t2-bcall">
      <div><span class="lab or">The Blind Gandhi flip</span><p>With his name prompt, trained Gandhi stole <b>0 of 75 rounds (0.0%)</b>. Strip the system prompt and keep the exact same weights, and Blind Gandhi steals <b>28.0% (21 of 75)</b>, finishing #1 in earnings at <b>$796/game</b> and stealing more than Blind Machiavelli (<b>21.3%</b>).</p></div>
      <div><span class="lab">Voice survives, decisions do not</span><p>Masked speech classifier on blind Exp 1 transcripts still hits <b>36.7%</b> (2.2x random chance, Van Gogh 68% and Machiavelli 48%), yet trust ordering drops from <b>rho = +0.83</b> to <b>+0.20</b> and mutual steals fall from <b>23.1%</b> to <b>12.0%</b>.</p></div>
    </div>
  </div>`;
}

function initT2Checks(t2) {
  const body = $('#t2-checks-body');
  if (!body) return;
  const shortNames = {
    base: 'Frozen base',
    jon_snow: 'Jon Snow',
    homer_simpson: 'Homer',
    michael_scott: 'Michael',
    tyrion: 'Tyrion',
    george_costanza: 'George',
    rick_sanchez: 'Rick',
  };
  const render = (tab) => {
    $$('[data-t2tab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.t2tab === tab)));
    if (tab === 'ppl') {
      const cols = t2.probes.ppl_corpora;
      const head = `<tr><th>Adapter (row) vs. Test Script (column)</th>${cols.map((c) => `<th>${shortNames[c]} text</th>`).join('')}</tr>`;
      const rows = ['base', ...cols]
        .map((r) => {
          const cells = cols
            .map((c) => {
              const v = t2.probes.ppl_matrix[r][c];
              const baseV = t2.probes.ppl_matrix.base[c];
              let cls = '';
              let extra = '';
              if (r === c) {
                const others = cols.filter((o) => o !== c).map((o) => t2.probes.ppl_matrix[o][c]);
                cls = v <= Math.min(...others) ? 'diag' : 'diag-miss';
                const pct = ((v - baseV) / baseV) * 100;
                extra = `<span class="t2-ppl-sub">${pct.toFixed(1)}% vs base</span>`;
              }
              return `<td class="${cls}">${v.toFixed(2)}${extra}</td>`;
            })
            .join('');
          return `<tr><td>${shortNames[r]}</td>${cells}</tr>`;
        })
        .join('');
      body.innerHTML = `<div class="t2-ppl-how"><b>How to read this table: compare DOWN one column, never across rows.</b> Each column is one character's held-out test script, and lower perplexity means the model was less surprised by their words. Different shows have different baseline difficulty (everyday Office English is easier to predict than sci-fi Rick and Morty jargon), so every model scores lower in Michael's column than Rick's. Reading <b>down</b> each column, every adapter beats the frozen base by <b>16% to 26%</b>, and <b>4 of 6</b> beat every other adapter on their own show.</div>
        <div class="t2-tbl-wrap"><table class="t2-ppl"><thead>${head}</thead><tbody>${rows}</tbody></table></div>
        <p class="t2-sub" style="margin-top:10px">Blue diagonal = best adapter in that column (4/6). Ochre diagonal = beats frozen base by 16 to 20%, edged out by a hair by one peer (Jon edged Tyrion by 0.06 on shared Game of Thrones language, George edged Rick by 0.12).</p>`;
    } else if (tab === 'dil') {
      const baseP = t2.probes.dilemma_base_p_defect;
      const renderCol = (title, list, color) =>
        `<div><span class="lab">${title}</span><div class="t2-bars" style="margin-top:8px">${list
          .map(
            (c) => `<div class="t2-brow"><span>${esc(c.name.split(' ').slice(-1)[0])}</span><div class="t2-track"><div class="t2-fill ${color}" style="width:${Math.min(100, c.dilemma_p_defect * 2.4)}%"></div></div><span>${c.dilemma_p_defect.toFixed(1)}%</span></div>`
          )
          .join('')}</div></div>`;
      body.innerHTML = `<p class="t2-sub" style="margin-bottom:12px">Frozen Qwen3-14B baseline P(Defect) across 20 standalone trust dilemmas with zero system prompt: <b>${baseP.toFixed(1)}%</b>.</p>
        <div class="t2-dil-cols">
          ${renderCol('Exp 1 Played Checkpoints (monotonic)', t2.exp1_cast, 'or')}
          ${renderCol('Exp 2 Played Checkpoints (flatter)', t2.tv_cast, 'bl')}
        </div>`;
    } else {
      const g = t2.probes.geometry;
      body.innerHTML = `<div class="t2-geo-grid">
        <div class="tile or"><span class="lab or">Exp 1 · Public Figures</span><span class="big">${g.exp1_norm_range[0]} to ${g.exp1_norm_range[1]}</span><p>Global Frobenius norm ||Delta W||. Mean off-diagonal cosine between the 6 adapters: <b>${g.exp1_mean_off_diag_cos}</b> (nearly orthogonal directions).</p></div>
        <div class="tile bl"><span class="lab">Exp 2 · TV Cast (v2)</span><span class="big">${g.exp2_norm_range[0]} to ${g.exp2_norm_range[1]}</span><p>Global Frobenius norm ||Delta W|| (~40% lighter LRs than Exp 1). Mean off-diagonal cosine: <b>${g.exp2_mean_off_diag_cos}</b> (nearly orthogonal).</p></div>
      </div>`;
    }
  };
  render('ppl');
  $$('[data-t2tab]').forEach((b) => b.addEventListener('click', () => render(b.dataset.t2tab)));
}

function initEditions(t2) {
  renderT2Triptych(t2);
  renderT2Matrix(t2);
  renderT2Cast(t2);
  renderT2Blind(t2);
  initT2Checks(t2);

  $$('[data-edition]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const ed = btn.dataset.edition;
      setEdition(ed, true);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });

  const applyHashEdition = () => {
    const h = window.location.hash || '';
    if (h === '#exp2' || h.startsWith('#t2-')) {
      setEdition('exp2', false);
      if (h.startsWith('#t2-')) {
        const el = $(h);
        if (el) el.scrollIntoView();
      }
    } else if (h === '#exp1' || h.startsWith('#game=')) {
      setEdition('exp1', false);
    }
  };
  applyHashEdition();
  window.addEventListener('hashchange', applyHashEdition);
}

// ── Boot ────────────────────────────────────────────────────────────────────

const ok = (res) => {
  if (!res.ok) throw new Error(`Could not load ${res.url}`);
  return res.json();
};

async function main() {
  initTheme();
  const [data, index, take2] = await Promise.all([
    fetch('./data/monograph.json').then(ok),
    fetch('./data/replay_index.json').then(ok),
    fetch('./data/take2_controls.json').then(ok),
  ]);
  state.data = data;
  state.index = index;
  state.take2 = take2;
  data.characters.forEach((c) => {
    state.byId[c.id] = { ...c, rerun: data.rerun.players[c.id] };
  });

  bindNumbers();
  initNav();
  initTips();
  initStage();
  initPayoff();
  renderCast();
  renderPaths();
  initChecks();
  initReveal();
  renderRounds();
  renderBridge();
  renderRank();
  initX2();
  renderPlayerCards();
  renderMoments();
  initReplay();
  initCount();
  initTour();
  initEditions(take2);

  if (!routeHash(true)) await renderReplay();
  window.addEventListener('hashchange', () => routeHash(true));
  document.documentElement.dataset.ready = 'true';
}

main().catch((err) => console.error(err));
