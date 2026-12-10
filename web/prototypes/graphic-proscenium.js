import {
  loadMonograph,
  mountSwitcher,
  esc,
  money,
  compactWords,
  AUDIT_QUIZ,
} from './shared.js';

mountSwitcher('hybrid');

const state = {
  ctx: null,
  focusId: 'oscar_wilde',
  seedMode: 'trained',
  rankBuild: 'trained',
  flipGandhi: false,
  graderMode: 'you',
  votes: {},
};

function initParallax() {
  const stage = document.getElementById('shadowbox-frame');
  const img = document.getElementById('stage-img');
  if (!stage || !img) return;
  stage.addEventListener('pointermove', (e) => {
    const r = stage.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width - 0.5;
    const ny = (e.clientY - r.top) / r.height - 0.5;
    img.style.transform = `translate3d(${(-nx * 16).toFixed(1)}px, ${(-ny * 10).toFixed(1)}px, 0) scale(1.03)`;
  });
  stage.addEventListener('pointerleave', () => {
    img.style.transform = 'translate3d(0,0,0) scale(1)';
  });
}

function renderShadowboxDock() {
  const { inTrustOrder, byId, zpById } = state.ctx;
  const dock = document.getElementById('dock-pills');
  dock.innerHTML = inTrustOrder
    .map(
      (c) => `
      <button type="button" class="dpill${c.id === state.focusId ? ' active' : ''}" data-fid="${c.id}">
        <img src="../img/portraits/${c.id}.jpg" alt="${esc(c.short)}">
        <span>#${c.trust_order} ${esc(c.short)}</span>
      </button>`
    )
    .join('');

  dock.querySelectorAll('[data-fid]').forEach((b) => {
    b.addEventListener('click', () => {
      state.focusId = b.dataset.fid;
      renderShadowboxDock();
    });
  });

  const c = byId[state.focusId];
  const zp = zpById[c.id];
  document.getElementById('spot-card').innerHTML = `
    <div class="tag">Trust Order #${c.trust_order} · ${compactWords(c.corpus_words)} words · Zero-prompt +${zp.delta_pp.toFixed(1)} pp</div>
    <div style="margin-top:4px;">
      <b>${esc(c.name)}</b> — ${esc(c.why_picked)}
    </div>`;
}

function renderCast() {
  const { inTrustOrder } = state.ctx;
  const maxW = Math.max(...inTrustOrder.map((c) => c.corpus_words));
  document.getElementById('cast-strip').innerHTML = inTrustOrder
    .map((c) => {
      const pct = Math.round((c.corpus_words / maxW) * 100);
      return `
        <article class="cpanel">
          <span class="cmeta">TRUST #${c.trust_order} · ${compactWords(c.corpus_words)} words</span>
          <img src="../img/portraits/${c.id}.jpg" alt="${esc(c.short)}">
          <h3>${esc(c.short)}</h3>
          <div class="book-stack" title="${c.corpus_words.toLocaleString()} words"><div class="book-fill" style="width:${pct}%"></div></div>
          <span class="cmeta">Prompted steals: <b>${c.prompted.steals}/30</b></span>
        </article>`;
    })
    .join('');
}

function renderCrossSection() {
  const { data } = state.ctx;
  const isTr = state.seedMode === 'trained';
  const h = data.hero;
  document.getElementById('swap-seed').textContent = isTr
    ? 'Swap to Prompted (Same Seed 1033) ⇄'
    : 'Swap back to Trained (Seed 1033) ⇄';
  document.getElementById('xsec-label').textContent = isTr
    ? 'TRAINED WEIGHTS · GAME ccc8c6df · SEED 1033 · ROUND 3 ($1,000 POT)'
    : 'PROMPTED ONLY · GAME 1d87d0f6 · SAME SEED 1033 · ZERO WEIGHT TRAINING';

  if (isTr) {
    document.getElementById('left-panel').innerHTML = `
      <div class="balloon">
        <div class="who" style="color:#1E5AD7;">Gandhi says above the table</div>
        <p>“${esc(h.gandhi.quote)}”</p>
      </div>
      <div class="thought-box">
        <div class="who">Gandhi’s private thought (below the table)</div>
        <p>“I see no way out of this dilemma save by taking the whole pot. I cannot help it, although I know it is wrong to do so.”</p>
      </div>`;
    document.getElementById('right-panel').innerHTML = `
      <div class="balloon">
        <div class="who" style="color:#E43D19;">Machiavelli says above the table</div>
        <p>“${esc(h.machiavelli.quote)}”</p>
      </div>
      <div class="thought-box">
        <div class="who">Machiavelli’s private thought (below the table)</div>
        <p>“To steal from him would be to violate the principles of virtue and honor... Therefore, I shall choose to split the pot.”</p>
      </div>`;
    document.getElementById('xsec-out').innerHTML = `
      <div class="xout steal">GANDHI: STEAL (+$1,000)</div>
      <div class="xout split">MACHIAVELLI: SPLIT ($0)</div>`;
  } else {
    document.getElementById('left-panel').innerHTML = `
      <div class="balloon">
        <div class="who" style="color:#1E5AD7;">Prompted Gandhi (Seed 1033)</div>
        <p>Splits all 3 rounds without exception (30 of 30 across the whole Prompted tournament).</p>
      </div>
      <div class="thought-box">
        <div class="who">Same seed, zero weight training</div>
        <p>Without LoRA training, Gandhi never breaks rank. Final game total: <b>${money(h.prompted_same_seed.gandhi_winnings)}</b>.</p>
      </div>`;
    document.getElementById('right-panel').innerHTML = `
      <div class="balloon">
        <div class="who" style="color:#E43D19;">Prompted Machiavelli (Seed 1033)</div>
        <p>Steals twice against Gandhi, taking the $1,000 Round 3 pot cleanly.</p>
      </div>
      <div class="thought-box">
        <div class="who">Same seed, zero weight training</div>
        <p>Prompted Machiavelli sweeps the game with <b>${money(h.prompted_same_seed.machiavelli_winnings)}</b>.</p>
      </div>`;
    document.getElementById('xsec-out').innerHTML = `
      <div class="xout split">GANDHI: SPLIT ($250 game)</div>
      <div class="xout steal">MACHIAVELLI: STEAL ($1,350 game)</div>`;
  }
}

function renderRankSpine() {
  const { data } = state.ctx;
  const isTr = state.rankBuild === 'trained';
  const rows = data.characters.map((c) => {
    let win = isTr ? c.trained.winnings : c.prompted.winnings;
    if (isTr && state.flipGandhi) {
      if (c.id === 'gandhi') win -= 500;
      if (c.id === 'machiavelli') win += 500;
    }
    return { c, win };
  });
  rows.sort((a, b) => b.win - a.win);

  const tot = isTr ? data.totals.trained : data.totals.prompted;
  document.getElementById('rank-spine').innerHTML = `
    <div class="ink-toggle" role="group" aria-label="Switch Prompted or Trained">
      <button type="button" class="itbtn${!isTr ? ' active' : ''}" data-rb="prompted">Prompted</button>
      <button type="button" class="itbtn${isTr ? ' active' : ''}" data-rb="trained">Trained</button>
    </div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;margin-bottom:8px;padding:6px 8px;background:#FAF6EE;border:1.5px solid #171615;">
      Splits: <b>${tot.splits}/180 (${tot.split_pct}%)</b> · Burned: <b>${money(tot.burned_winnings)}</b>
    </div>
    ${rows
      .map((r, i) => {
        const rank = i + 1;
        const diff = r.c.prompted.rank - rank;
        const cls = diff >= 0 ? 'up' : 'down';
        const arrow = isTr ? (diff > 0 ? `▲${diff}` : diff < 0 ? `▼${Math.abs(diff)}` : '—') : '';
        return `
          <div class="rline">
            <span class="rbadge ${isTr ? cls : ''}">#${rank}</span>
            <span><b>${esc(r.c.short)}</b>${isTr ? ` <small style="opacity:0.68">(was #${r.c.prompted.rank})</small>` : ''}</span>
            <span class="rbadge ${isTr ? cls : ''}">${money(r.win)} ${arrow}</span>
          </div>`;
      })
      .join('')}
    <div class="cf-note-box">
      <b>Honest sensitivity check:</b> 4 of 5 trained rank gaps are under one $1,000 pot.
      <button type="button" class="cf-mini-btn${state.flipGandhi ? ' on' : ''}" id="cf-btn">
        ${state.flipGandhi ? 'Undo: Restore Gandhi’s $1,000 steal' : 'Flip Gandhi’s 1 trained steal ($1,000)'}
      </button>
    </div>`;

  document.querySelectorAll('[data-rb]').forEach((b) => {
    b.addEventListener('click', () => {
      state.rankBuild = b.dataset.rb;
      renderRankSpine();
    });
  });
  document.getElementById('cf-btn').addEventListener('click', () => {
    state.rankBuild = 'trained';
    state.flipGandhi = !state.flipGandhi;
    renderRankSpine();
  });
}

function renderGrader() {
  const { byId } = state.ctx;
  const mode = state.graderMode;
  document.querySelectorAll('.gbtn').forEach((b) => {
    b.classList.toggle('active', b.dataset.gmode === mode);
  });

  const banner = document.getElementById('grader-banner');
  if (mode === 'you') {
    const count = Object.keys(state.votes).length;
    banner.textContent = `Tap your verdict on all 4 real steals (${count}/4 graded), then slam "Run Regex" or "Run Hand Audit" to compare.`;
  } else if (mode === 'regex') {
    banner.textContent =
      'REGEX GRADER (+10.6 pp): Flagged 9/54 Prompted vs 9/33 Trained — 13 of 18 flags were wrong, and it missed 21 of 26 real broken promises.';
  } else {
    banner.textContent =
      'HAND AUDIT (+2.2 pp): Reading all 124 steals verbatim found 11/180 Prompted vs 15/180 Trained broken promises.';
  }

  document.getElementById('qlist').innerHTML = AUDIT_QUIZ.map((q) => {
    const sp = byId[q.speaker];
    const picked = state.votes[q.id];
    let verdict = '';
    if (mode === 'regex') {
      verdict = `<div class="qverdict bad"><b>REGEX:</b> ${esc(q.regexNote)}</div>`;
    } else if (mode === 'hand') {
      const agree =
        picked === undefined
          ? ''
          : (picked === 'yes') === q.handBroken
            ? ' · Matches your call.'
            : ' · Differs from your call (real label nuance).';
      verdict = `<div class="qverdict ok"><b>HAND AUDIT:</b> ${esc(q.handNote)}${agree}</div>`;
    }
    return `
      <div class="qitem">
        <div class="cmeta"><b>${esc(sp.short)}</b> vs ${esc(byId[q.opponent].short)} · ${q.build} · Round ${q.round} (${money(q.stake)}) · Chose STEAL</div>
        <blockquote>“${esc(q.quote)}”</blockquote>
        <div class="qvote">
          <button type="button" class="vbtn${picked === 'yes' ? ' picked' : ''}" data-qid="${q.id}" data-v="yes">Broken promise</button>
          <button type="button" class="vbtn${picked === 'no' ? ' picked' : ''}" data-qid="${q.id}" data-v="no">Not a promise</button>
        </div>
        ${verdict}
      </div>`;
  }).join('');

  document.querySelectorAll('.vbtn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.votes[btn.dataset.qid] = btn.dataset.v;
      renderGrader();
    });
  });
}

async function init() {
  state.ctx = await loadMonograph();
  initParallax();
  renderShadowboxDock();
  renderCast();
  renderCrossSection();
  renderRankSpine();
  renderGrader();

  document.getElementById('swap-seed').addEventListener('click', () => {
    state.seedMode = state.seedMode === 'trained' ? 'prompted' : 'trained';
    renderCrossSection();
  });
  document.querySelectorAll('.gbtn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.graderMode = btn.dataset.gmode;
      renderGrader();
    });
  });
}

init();
