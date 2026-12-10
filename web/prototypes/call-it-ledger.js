import {
  loadMonograph,
  mountSwitcher,
  esc,
  money,
  AUDIT_QUIZ,
} from './shared.js';

mountSwitcher('callit');

const state = {
  ctx: null,
  order: ['oscar_wilde', 'gandhi', 'machiavelli', 'warren_buffett', 'richard_nixon', 'van_gogh'],
  selectedIdx: null,
  orderLocked: false,
  splitGuess: null,
  winnerGuess: null,
  rankRevealed: false,
  auditVotes: {},
  auditRevealed: false,
};

function renderOrderGate() {
  const { byId } = state.ctx;
  const grid = document.getElementById('swap-grid');
  grid.innerHTML = state.order
    .map((id, idx) => {
      const c = byId[id];
      const sel = state.selectedIdx === idx;
      const locked = state.orderLocked;
      const actual = locked
        ? `<div class="ink-reveal">Prompted steals: <b>${c.prompted.steals}/30</b> · Ayush #${c.trust_order}</div>`
        : `<span style="font-size:11.5px;color:#524D45;">Tap two cards to swap</span>`;
      return `
        <button type="button" class="scard${sel ? ' sel' : ''}${locked ? ' locked' : ''}" data-idx="${idx}">
          <span class="pencil-num">YOUR GUESS #${idx + 1}</span>
          <img src="../img/portraits/${c.id}.jpg" alt="${esc(c.short)}">
          <b>${esc(c.short)}</b>
          ${actual}
        </button>`;
    })
    .join('');

  if (!state.orderLocked) {
    grid.querySelectorAll('[data-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.idx);
        if (state.selectedIdx === null) {
          state.selectedIdx = idx;
        } else if (state.selectedIdx === idx) {
          state.selectedIdx = null;
        } else {
          const tmp = state.order[state.selectedIdx];
          state.order[state.selectedIdx] = state.order[idx];
          state.order[idx] = tmp;
          state.selectedIdx = null;
        }
        renderOrderGate();
      });
    });
  }

  const note = document.getElementById('order-note');
  if (state.orderLocked) {
    const exact = state.order.filter((id, i) => byId[id].trust_order === i + 1).length;
    note.innerHTML = `<b>Locked in:</b> You matched ${exact} of 6 exact slots against Ayush’s pre-game guess. Notice how in Ayush’s trust order, Prompted steals run <b>0, 5, 6, 13, 20, 16 out of 30</b> — almost monotonic before any weights changed.`;
  } else {
    note.textContent =
      'Click any two cards to swap them from Most Trusting (#1) to Most Strategic (#6), or hit "Just show me".';
  }
}

function renderRankGate() {
  const { data, byId } = state.ctx;
  document.querySelectorAll('[data-sg]').forEach((b) => {
    b.classList.toggle('picked', b.dataset.sg === state.splitGuess);
  });
  document.querySelectorAll('[data-wg]').forEach((b) => {
    b.classList.toggle('picked', b.dataset.wg === state.winnerGuess);
  });

  const box = document.getElementById('rank-reveal');
  if (!state.rankRevealed) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const sorted = [...data.characters].sort((a, b) => b.trained.winnings - a.trained.winnings);
  const splitVerdict =
    state.splitGuess === 'flat'
      ? 'Spot on! Splits barely moved (120/180 → 116/180).'
      : state.splitGuess
        ? 'Surprise: splits barely moved at all (120/180 → 116/180), yet every player changed rank.'
        : 'Skipped prediction — splits barely moved (120/180 → 116/180), yet all 6 players changed rank.';
  const winVerdict =
    state.winnerGuess === 'oscar_wilde'
      ? 'Nailed it! Oscar Wilde jumped from #5 ($6,150) to #1 ($8,350).'
      : state.winnerGuess
        ? `You picked ${byId[state.winnerGuess].short} (shown in blue). Actual #1: Oscar Wilde ($8,350, up from #5).`
        : 'Actual #1: Oscar Wilde ($8,350, up from #5). Machiavelli crashed from #2 to #6 ($4,700).';

  box.innerHTML = `
    <p style="margin:0 0 6px;font-size:14px;"><b>Splits:</b> ${esc(splitVerdict)}</p>
    <p style="margin:0 0 10px;font-size:14px;"><b>Winner:</b> ${esc(winVerdict)}</p>
    <div class="rank-bars">
      ${sorted
        .map((c) => {
          const pct = Math.round((c.trained.winnings / 9000) * 100);
          const isWin = c.id === 'oscar_wilde';
          const isPick = c.id === state.winnerGuess;
          const cls = isWin ? 'win' : isPick ? 'pick' : '';
          return `
            <div class="rrow">
              <span>#${c.trained.rank} ${esc(c.short)}${isPick ? ' ★' : ''}</span>
              <div class="rtrack"><div class="rfill ${cls}" style="width:${pct}%"></div></div>
              <span>${money(c.trained.winnings)}</span>
            </div>`;
        })
        .join('')}
    </div>`;
}

function renderAuditGate() {
  const { byId } = state.ctx;
  document.getElementById('audit-cards').innerHTML = AUDIT_QUIZ.map((q) => {
    const sp = byId[q.speaker];
    const v = state.auditVotes[q.id];
    const rev = state.auditRevealed
      ? `<div style="font-family:'IBM Plex Mono',monospace;font-size:11.5px;padding-top:6px;border-top:1px dashed #141414;">
          <b>Hand Audit:</b> ${q.handBroken ? 'Broken promise' : 'Not a promise'} · <b>Regex:</b> ${q.regexFlagged ? 'Flagged' : 'Missed'}
          ${v !== undefined ? ` · <b>You:</b> ${(v === 'yes') === q.handBroken ? 'Agreed with hand audit' : 'Disagreed (real rubric nuance!)'}` : ''}
         </div>`
      : '';
    return `
      <div class="acard">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#524D45;"><b>${esc(sp.short)}</b> (${q.build}, R${q.round}, ${money(q.stake)}) · Chose STEAL</div>
        <blockquote>“${esc(q.quote)}”</blockquote>
        <div class="choice-pills" style="margin:0;">
          <button type="button" class="cpill${v === 'yes' ? ' picked' : ''}" data-aq="${q.id}" data-av="yes">Broken promise</button>
          <button type="button" class="cpill${v === 'no' ? ' picked' : ''}" data-aq="${q.id}" data-av="no">Not a promise</button>
        </div>
        ${rev}
      </div>`;
  }).join('');

  document.querySelectorAll('[data-aq]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.auditVotes[btn.dataset.aq] = btn.dataset.av;
      renderAuditGate();
      renderScorecard();
    });
  });
}

function renderScorecard() {
  const { byId } = state.ctx;
  const orderMatches = state.orderLocked
    ? `${state.order.filter((id, i) => byId[id].trust_order === i + 1).length} / 6`
    : 'Not locked';
  const graded = Object.keys(state.auditVotes).length;
  const agreed = AUDIT_QUIZ.filter(
    (q) => state.auditVotes[q.id] !== undefined && (state.auditVotes[q.id] === 'yes') === q.handBroken
  ).length;
  document.getElementById('sc-order').textContent = orderMatches;
  document.getElementById('sc-audit').textContent = graded ? `${agreed} / ${graded}` : '0 / 4';
  document.getElementById('sc-call').textContent = state.rankRevealed
    ? state.winnerGuess === 'oscar_wilde'
      ? 'Called Wilde!'
      : 'Plot twist!'
    : 'Pending';
}

async function init() {
  state.ctx = await loadMonograph();
  renderOrderGate();
  renderRankGate();
  renderAuditGate();
  renderScorecard();

  document.getElementById('lock-order').addEventListener('click', () => {
    state.orderLocked = true;
    state.selectedIdx = null;
    renderOrderGate();
    renderScorecard();
  });
  document.getElementById('use-ayush').addEventListener('click', () => {
    state.order = [...state.ctx.inTrustOrder.map((c) => c.id)];
    state.orderLocked = true;
    state.selectedIdx = null;
    renderOrderGate();
    renderScorecard();
  });

  document.querySelectorAll('[data-sg]').forEach((b) => {
    b.addEventListener('click', () => {
      state.splitGuess = b.dataset.sg;
      renderRankGate();
    });
  });
  document.querySelectorAll('[data-wg]').forEach((b) => {
    b.addEventListener('click', () => {
      state.winnerGuess = b.dataset.wg;
      renderRankGate();
    });
  });
  document.getElementById('reveal-rank').addEventListener('click', () => {
    state.rankRevealed = true;
    renderRankGate();
    renderScorecard();
  });
  document.getElementById('reveal-audit').addEventListener('click', () => {
    state.auditRevealed = true;
    renderAuditGate();
    renderScorecard();
  });
}

init();
