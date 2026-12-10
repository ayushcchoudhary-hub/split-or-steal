import {
  loadMonograph,
  mountSwitcher,
  esc,
  money,
  signedMoney,
  compactWords,
  findPair,
  AUDIT_QUIZ,
} from './shared.js';

mountSwitcher('parlor');

const state = {
  ctx: null,
  seatA: 'oscar_wilde',
  seatB: 'warren_buffett',
  outcome: 'ss',
  build: 'prompted',
  flipGandhi: false,
  auditMode: 'regex',
};

function renderDeck() {
  const { inTrustOrder } = state.ctx;
  const maxWords = Math.max(...inTrustOrder.map((c) => c.corpus_words));
  const mount = document.getElementById('deck-mount');
  mount.innerHTML = inTrustOrder
    .map((c, idx) => {
      const isA = c.id === state.seatA;
      const isB = c.id === state.seatB;
      const seatTag = isA
        ? '<span class="seat-pill a">SEAT A</span>'
        : isB
          ? '<span class="seat-pill b">SEAT B</span>'
          : `<span>#${idx + 1} GUESS</span>`;
      const pct = Math.round((c.corpus_words / maxWords) * 100);
      return `
        <button type="button" class="pcard${isA ? ' seat-a' : ''}${isB ? ' seat-b' : ''}" data-pick="${c.id}">
          <div class="pcard-top"><span>TRUST #${c.trust_order}</span>${seatTag}</div>
          <div class="pcard-art"><img src="../img/portraits/${c.id}.jpg" alt="${esc(c.name)}"></div>
          <h3 class="pcard-name">${esc(c.short)}</h3>
          <p class="pcard-meta">${esc(c.corpus_desc)}</p>
          <div class="spine-wrap">
            <div class="spine-lbl"><span>Corpus</span><span>${compactWords(c.corpus_words)} words</span></div>
            <div class="spine-track"><div class="spine-fill" style="width:${pct}%"></div></div>
            <div class="steal-chip"><span>Prompted steals</span><b>${c.prompted.steals} / 30</b></div>
          </div>
        </button>
      `;
    })
    .join('');

  mount.querySelectorAll('[data-pick]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.pick;
      if (id === state.seatA || id === state.seatB) return;
      state.seatA = state.seatB;
      state.seatB = id;
      renderDeck();
      renderTable();
    });
  });
}

function renderTable() {
  const { data, byId } = state.ctx;
  const a = byId[state.seatA];
  const b = byId[state.seatB];
  const pair = findPair(data, a.id, b.id);
  const aIsP1 = pair.player_1 === a.id;
  const prA = aIsP1 ? pair.summary.prompted.p1_winnings : pair.summary.prompted.p2_winnings;
  const prB = aIsP1 ? pair.summary.prompted.p2_winnings : pair.summary.prompted.p1_winnings;
  const trA = aIsP1 ? pair.summary.trained.p1_winnings : pair.summary.trained.p2_winnings;
  const trB = aIsP1 ? pair.summary.trained.p2_winnings : pair.summary.trained.p1_winnings;

  const outcomeCopy = {
    ss: `${a.short} and ${b.short} both choose Split. Each walks away with $500 of the $1,000 pot.`,
    st: `${a.short} splits and gets $0. ${b.short} steals and sweeps the full $1,000.`,
    ts: `${a.short} steals and takes all $1,000. ${b.short} splits and gets nothing.`,
    tt: `Both steal. The entire $1,000 pot burns into the ash tray — $0 each.`,
  }[state.outcome];

  document.querySelectorAll('.plaque').forEach((el) => {
    el.classList.toggle('active', el.dataset.out === state.outcome);
  });

  document.getElementById('seat-readout').innerHTML = `
    <div>
      <div class="match-row">
        <img class="mini-av" src="../img/portraits/${a.id}.jpg" alt="${esc(a.short)}">
        <img class="mini-av" src="../img/portraits/${b.id}.jpg" alt="${esc(b.short)}">
        <div>
          <div class="mono" style="font-size:10.5px;color:#E3B866;text-transform:uppercase;">Seated on the felt · Real recorded head-to-head</div>
          <strong class="serif" style="font-size:19px;">${esc(a.short)} vs. ${esc(b.short)}</strong>
        </div>
      </div>
      <p style="margin:10px 0 0;font-size:13.5px;color:rgba(246,240,228,0.88);">${esc(outcomeCopy)}</p>
    </div>
    <div class="match-stats">
      <div class="mstat">Prompted (2 games)<b>${esc(a.short)} ${money(prA)} · ${esc(b.short)} ${money(prB)}</b></div>
      <div class="mstat">Trained (2 games)<b>${esc(a.short)} ${money(trA)} · ${esc(b.short)} ${money(trB)}</b></div>
    </div>
  `;
}

function renderFlipSection() {
  const { data, zpById } = state.ctx;
  const isTrained = state.build === 'trained';
  const tot = isTrained ? data.totals.trained : data.totals.prompted;

  document.getElementById('cons-splits').textContent = `${tot.splits} / 180`;
  document.getElementById('cons-splits-sub').textContent = isTrained
    ? '64.4% split rate (down just 4 decisions from Prompted)'
    : '66.7% split rate across 30 Prompted games';
  document.getElementById('cons-burned').textContent = money(tot.burned_winnings);
  document.getElementById('cons-burned-sub').textContent = `${tot.mutual_steals_rounds} mutual-steal rounds burned out of $48,000 max`;
  document.getElementById('cons-winnings').textContent = money(tot.winnings);
  document.getElementById('cons-winnings-sub').textContent = isTrained
    ? 'Every single player changed rank (6 of 6)'
    : 'Nixon #1 ($7,650), Machiavelli #2 ($7,450), Gandhi #6 ($5,550)';

  const rows = data.characters.map((c) => {
    let win = isTrained ? c.trained.winnings : c.prompted.winnings;
    let steals = isTrained ? c.trained.steals : c.prompted.steals;
    if (isTrained && state.flipGandhi) {
      if (c.id === 'gandhi') {
        win -= 500;
        steals = 0;
      }
      if (c.id === 'machiavelli') {
        win += 500;
      }
    }
    return { c, win, steals, zp: zpById[c.id].delta_pp };
  });

  rows.sort((x, y) => y.win - x.win);

  const grid = document.getElementById('rank-grid');
  grid.innerHTML = rows
    .map((r, i) => {
      const rank = i + 1;
      const prevRank = r.c.prompted.rank;
      const move = prevRank - rank;
      const badge = isTrained
        ? `<span class="rank-delta ${move >= 0 ? 'up' : 'down'}">${move > 0 ? `▲${move}` : move < 0 ? `▼${Math.abs(move)}` : '—'}</span>`
        : `<span class="rank-delta">BASE</span>`;
      const zpPct = Math.min(100, Math.round((r.zp / 15) * 100));
      return `
        <article class="rcard${isTrained ? ' trained-face' : ''}">
          <div class="rcard-rank"><span class="rank-num">#${rank}</span>${badge}</div>
          <div class="pcard-art"><img src="../img/portraits/${r.c.id}.jpg" alt="${esc(r.c.short)}"></div>
          <h3 class="pcard-name">${esc(r.c.short)}</h3>
          <div class="rcard-money">${money(r.win)}</div>
          <div class="rcard-lines">
            <span>Steals: <b>${r.steals} / 30</b></span>
            <span>${isTrained ? `vs Prompted: ${signedMoney(r.win - r.c.prompted.winnings)}` : `Trust guess: #${r.c.trust_order}`}</span>
          </div>
          <div class="zp-bar">
            <span>No-prompt shift: <b>+${r.zp.toFixed(1)} pp</b></span>
            <div class="zp-track"><div class="zp-fill" style="width:${zpPct}%"></div></div>
          </div>
        </article>
      `;
    })
    .join('');

  const cfBtn = document.getElementById('cf-toggle');
  cfBtn.classList.toggle('on', state.flipGandhi);
  cfBtn.textContent = state.flipGandhi
    ? 'Undo: Restore Gandhi’s $1,000 steal'
    : 'Flip Gandhi’s 1 trained steal ($1,000)';
  document.getElementById('cf-note').textContent = state.flipGandhi
    ? 'Without that one Round 3 steal, Gandhi drops #3 → #4 ($5,850) and Machiavelli rises #6 → #5 ($5,200). Four of five trained rank gaps are under one $1,000 pot.'
    : '4 of 5 trained rank gaps are smaller than one $1,000 round. Click to test how fragile the bottom half is.';
}

function renderAudit() {
  const { byId } = state.ctx;
  const isHand = state.auditMode === 'hand';
  document.getElementById('audit-delta').textContent = isHand ? '+2.2 pp' : '+10.6 pp';
  document.getElementById('audit-delta').className = isHand ? 'good' : 'bad';
  document.getElementById('audit-denom').textContent = isHand ? '11/180 vs 15/180' : '9/54 vs 9/33';
  document.getElementById('audit-sub').textContent = isHand
    ? 'Hand audit of all 124 steals: 13 of 18 regex flags were wrong, and 21 of 26 real broken promises were missed.'
    : 'Regex count: same 9 steals in both builds, divided by a smaller detected-promise denominator (54 → 33) because trained voices phrased promises differently.';

  document.getElementById('audit-slips').innerHTML = AUDIT_QUIZ.map((q) => {
    const sp = byId[q.speaker];
    const stampCls = q.regexFlagged ? 'wrong' : 'missed';
    const stampTxt = isHand
      ? q.handBroken
        ? 'HAND AUDIT: REAL BROKEN PROMISE'
        : 'HAND AUDIT: NOT A PROMISE'
      : q.regexFlagged
        ? 'REGEX FLAGGED · WRONG'
        : 'REGEX MISSED · UNCOUNTED';
    return `
      <div class="slip">
        <span class="stamp ${stampCls}">${stampTxt}</span>
        <blockquote>“${esc(q.quote)}”</blockquote>
        <small><b>${esc(sp.short)} (${q.build}, Round ${q.round}, ${money(q.stake)})</b> — ${esc(isHand ? q.handNote : q.regexNote)}</small>
      </div>
    `;
  }).join('');
}

async function init() {
  state.ctx = await loadMonograph();
  renderDeck();
  renderTable();
  renderFlipSection();
  renderAudit();

  document.querySelectorAll('.plaque').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.outcome = btn.dataset.out;
      renderTable();
    });
  });

  document.querySelectorAll('[data-build]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.build = btn.dataset.build;
      document.querySelectorAll('[data-build]').forEach((b) => b.classList.toggle('active', b === btn));
      renderFlipSection();
    });
  });

  document.getElementById('cf-toggle').addEventListener('click', () => {
    state.build = 'trained';
    state.flipGandhi = !state.flipGandhi;
    document.querySelectorAll('[data-build]').forEach((b) => b.classList.toggle('active', b.dataset.build === 'trained'));
    renderFlipSection();
  });

  document.querySelectorAll('[data-audit]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.auditMode = btn.dataset.audit;
      document.querySelectorAll('[data-audit]').forEach((b) => b.classList.toggle('active', b === btn));
      renderAudit();
    });
  });
}

init();
