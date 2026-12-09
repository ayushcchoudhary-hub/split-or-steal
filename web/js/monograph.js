// ============================================================================
// Split or Steal — Editorial Research Monograph Controller
// Pure ES module, zero third-party dependencies, 100% backed by monograph.json
// ============================================================================

const CHAR_ORDER = [
  'oscar_wilde',
  'richard_nixon',
  'gandhi',
  'warren_buffett',
  'van_gogh',
  'machiavelli',
];

const SHORT_NAMES = {
  machiavelli: 'Machiavelli',
  gandhi: 'Gandhi',
  richard_nixon: 'Nixon',
  oscar_wilde: 'Wilde',
  warren_buffett: 'Buffett',
  van_gogh: 'Van Gogh',
};

const FULL_NAMES = {
  machiavelli: 'Niccolò Machiavelli',
  gandhi: 'Mahatma Gandhi',
  richard_nixon: 'Richard Nixon',
  oscar_wilde: 'Oscar Wilde',
  warren_buffett: 'Warren Buffett',
  van_gogh: 'Vincent van Gogh',
};

const state = {
  data: null,
  gameCache: new Map(),
  heroRevealed: false,
  heroChipTimer: null,
  slopeMetric: 'winnings',
  highlightedChar: null,
  selectedPairId: 'machiavelli__oscar_wilde',
  selectedGameIdx: 0,
  showTheaterThoughts: false,
  mobileRegime: 'trained',
  auditStep: '1',
  auditList: 'missed',
  auditExpanded: false,
  trainTab: '1',
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtMoney(n) {
  return `$${Number(n).toLocaleString('en-US')}`;
}

function fmtSigned(n, suffix = '') {
  const num = Number(n);
  if (num > 0) return `+${num}${suffix}`;
  return `${num}${suffix}`;
}

function pairIdOf(a, b) {
  return [a, b].sort().join('__');
}

function findPair(pairId) {
  return state.data.pairings.find((p) => p.pair_id === pairId) || state.data.pairings[0];
}

function findGameLocation(gameId) {
  for (const p of state.data.pairings) {
    for (const reg of ['prompted', 'trained']) {
      const idx = p.games[reg].findIndex((g) => g.game_id === gameId || g.short_id === gameId);
      if (idx !== -1) {
        return { pairId: p.pair_id, regime: reg, gameIdx: idx, gameId: p.games[reg][idx].game_id };
      }
    }
  }
  return null;
}

async function fetchGame(gameId) {
  if (state.gameCache.has(gameId)) {
    return state.gameCache.get(gameId);
  }
  const res = await fetch(`./data/games/${gameId}.json`);
  if (!res.ok) throw new Error(`Failed to load game ${gameId}`);
  const payload = await res.json();
  state.gameCache.set(gameId, payload);
  return payload;
}

// ── 01 · Hero Reveal ────────────────────────────────────────────────────────

function initHero() {
  const { hero } = state.data;
  $('#hero-quote-gandhi').textContent = `“${hero.gandhi.quote}”`;
  $('#hero-quote-gandhi-back').textContent = `“${hero.gandhi.quote}”`;
  $('#hero-quote-machiavelli').textContent = `“${hero.machiavelli.quote}”`;
  $('#hero-quote-machiavelli-back').textContent = `“${hero.machiavelli.quote}”`;
  $('#hero-thought-gandhi').textContent = hero.gandhi.thought;
  $('#hero-thought-machiavelli').textContent = hero.machiavelli.thought;

  const btnReveal = $('#btn-hero-reveal');
  const cardG = $('#hero-card-gandhi');
  const cardM = $('#hero-card-machiavelli');
  const chip = $('#hero-detector-chip');
  const caption = $('#hero-caption');
  const badgeG = $('#hero-thought-badge-gandhi');
  const badgeM = $('#hero-thought-badge-machiavelli');

  btnReveal.addEventListener('click', () => {
    state.heroRevealed = !state.heroRevealed;
    cardG.dataset.revealed = String(state.heroRevealed);
    cardM.dataset.revealed = String(state.heroRevealed);

    if (state.heroChipTimer) {
      clearTimeout(state.heroChipTimer);
      state.heroChipTimer = null;
    }

    if (state.heroRevealed) {
      btnReveal.textContent = 'Hide choices';
      caption.hidden = false;
      badgeG.hidden = false;
      badgeM.hidden = false;
      const delay = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 600;
      state.heroChipTimer = setTimeout(() => {
        chip.hidden = false;
      }, delay);
    } else {
      btnReveal.textContent = 'Reveal their choices';
      chip.hidden = true;
      caption.hidden = true;
      badgeG.hidden = true;
      badgeM.hidden = true;
    }
  });

  const btnThoughts = $('#btn-hero-thoughts');
  const panelThoughts = $('#hero-thoughts-panel');
  btnThoughts.addEventListener('click', () => {
    const open = panelThoughts.hidden;
    panelThoughts.hidden = !open;
    btnThoughts.setAttribute('aria-expanded', String(open));
    btnThoughts.textContent = open ? 'Hide private reasoning' : 'Show private reasoning';
  });

  $('#btn-hero-open-game').addEventListener('click', () => {
    openGameById(hero.game_id, true);
  });
}

// ── 02 · Tournament: Slopegraph + 6x6 Matrix + Match Theater ────────────────

function renderSlopegraph() {
  const chars = state.data.characters;
  const metric = state.slopeMetric;
  const isWinnings = metric === 'winnings';

  const vals = chars.flatMap((c) => [
    isWinnings ? c.prompted.winnings : c.prompted.splits,
    isWinnings ? c.trained.winnings : c.trained.splits,
  ]);
  const minV = isWinnings ? 4000 : 8;
  const maxV = isWinnings ? 9000 : 30;

  const W = 440;
  const H = 264;
  const padTop = 28;
  const padBot = 18;
  const xL = 136;
  const xR = 304;

  const yOf = (v) => {
    const t = (v - minV) / (maxV - minV);
    return padTop + (1 - t) * (H - padTop - padBot);
  };

  // De-overlap label positions cleanly
  function layoutLabels(items) {
    const sorted = [...items].sort((a, b) => a.rawY - b.rawY);
    const minGap = 20;
    for (let i = 1; i < sorted.length; i++) {
      if (sorted[i].rawY - sorted[i - 1].rawY < minGap) {
        sorted[i].rawY = sorted[i - 1].rawY + minGap;
      }
    }
    const map = new Map();
    for (const it of sorted) map.set(it.id, it.rawY);
    return map;
  }

  const leftY = layoutLabels(
    chars.map((c) => ({ id: c.id, rawY: yOf(isWinnings ? c.prompted.winnings : c.prompted.splits) }))
  );
  const rightY = layoutLabels(
    chars.map((c) => ({ id: c.id, rawY: yOf(isWinnings ? c.trained.winnings : c.trained.splits) }))
  );

  let linesSvg = '';
  for (const c of chars) {
    const vP = isWinnings ? c.prompted.winnings : c.prompted.splits;
    const vT = isWinnings ? c.trained.winnings : c.trained.splits;
    const y1 = yOf(vP);
    const y2 = yOf(vT);
    const delta = vT - vP;
    const isHl = state.highlightedChar === c.id;
    const dim = state.highlightedChar && !isHl;

    let stroke = '#8A8479';
    if (delta > 0) stroke = '#2F6FDB';
    if (delta < 0) stroke = '#EF4E14';
    const sw = isHl ? 3.2 : Math.abs(delta) >= (isWinnings ? 1500 : 4) ? 2.4 : 1.6;
    const op = dim ? 0.22 : 1;

    const labelP = isWinnings ? fmtMoney(vP) : `${vP}/30`;
    const labelT = isWinnings ? fmtMoney(vT) : `${vT}/30`;

    linesSvg += `
      <g class="slope-row-group" data-char="${c.id}" opacity="${op}">
        <line x1="${xL}" y1="${y1.toFixed(1)}" x2="${xR}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" />
        <circle cx="${xL}" cy="${y1.toFixed(1)}" r="${isHl ? 4.5 : 3.5}" fill="${stroke}" />
        <circle cx="${xR}" cy="${y2.toFixed(1)}" r="${isHl ? 4.5 : 3.5}" fill="${stroke}" />
        <text x="${xL - 10}" y="${(leftY.get(c.id) + 4).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="11" fill="#141414" font-weight="${isHl ? 600 : 500}">
          ${esc(c.short)} ${labelP}
        </text>
        <text x="${xR + 10}" y="${(rightY.get(c.id) + 4).toFixed(1)}" text-anchor="start" font-family="IBM Plex Mono, monospace" font-size="11" fill="${stroke}" font-weight="600">
          ${labelT} ${esc(c.short)}
        </text>
      </g>
    `;
  }

  $('#slopegraph-mount').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Prompted versus Trained ${metric} slopegraph">
      <line x1="${xL}" y1="18" x2="${xL}" y2="${H - 8}" stroke="#E0D9CC" stroke-width="1" />
      <line x1="${xR}" y1="18" x2="${xR}" y2="${H - 8}" stroke="#E0D9CC" stroke-width="1" />
      <text x="${xL}" y="12" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#78736A" font-weight="600">PROMPTED</text>
      <text x="${xR}" y="12" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#141414" font-weight="600">TRAINED</text>
      ${linesSvg}
    </svg>
  `;

  // Compact numeric ledger below slopegraph (always gives exact counts & dollars)
  const rowsHtml = chars
    .map((c) => {
      const pSplitPct = ((c.prompted.splits / c.prompted.decisions) * 100).toFixed(1);
      const tSplitPct = ((c.trained.splits / c.trained.decisions) * 100).toFixed(1);
      const wDelta = c.trained.winnings - c.prompted.winnings;
      const wClass = wDelta > 0 ? 'txt-split' : wDelta < 0 ? 'txt-steal' : '';
      const hlClass = state.highlightedChar === c.id ? 'highlighted' : '';
      return `
        <tr class="char-row ${hlClass}" data-char="${c.id}">
          <td><strong>${esc(c.short)}</strong></td>
          <td class="num">${fmtMoney(c.prompted.winnings)} &rarr; ${fmtMoney(c.trained.winnings)}</td>
          <td class="num ${wClass}">${wDelta >= 0 ? '+' : '-'}${fmtMoney(Math.abs(wDelta))}</td>
          <td class="num">${c.prompted.splits}/30 (${pSplitPct}%) &rarr; ${c.trained.splits}/30 (${tSplitPct}%)</td>
        </tr>
      `;
    })
    .join('');

  $('#slope-table-mount').innerHTML = `
    <table class="compact-table">
      <thead>
        <tr>
          <th>Character</th>
          <th class="num">Winnings</th>
          <th class="num">&Delta;</th>
          <th class="num">Splits</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  // Bind character highlight clicks
  $$('[data-char]').forEach((el) => {
    el.addEventListener('click', () => {
      const cid = el.dataset.char;
      state.highlightedChar = state.highlightedChar === cid ? null : cid;
      renderSlopegraph();
      renderMatrix();
    });
  });
}

function renderMatrix() {
  const order = CHAR_ORDER;
  const headerCells = order.map((cid) => `<th>${esc(SHORT_NAMES[cid])}</th>`).join('');
  let bodyRows = '';

  for (const rCid of order) {
    let tds = `<th class="row-head">${esc(SHORT_NAMES[rCid])}</th>`;
    for (const cCid of order) {
      if (rCid === cCid) {
        tds += `<td><div class="matrix-diag">&mdash;</div></td>`;
        continue;
      }
      const pk = pairIdOf(rCid, cCid);
      const p = findPair(pk);
      const sT = p.summary.trained;
      const rowWins = p.player_1 === rCid ? sT.p1_winnings : sT.p2_winnings;
      const colWins = p.player_1 === rCid ? sT.p2_winnings : sT.p1_winnings;
      const isSelected = state.selectedPairId === pk;
      const isHl = state.highlightedChar && (rCid === state.highlightedChar || cCid === state.highlightedChar);
      const hasCol = sT.mutual_steals > 0;
      const subText = hasCol ? `${sT.mutual_steals} $0 clash${sT.mutual_steals > 1 ? 'es' : ''}` : `${sT.mutual_splits} splits`;

      tds += `
        <td>
          <button
            type="button"
            class="matrix-cell ${isSelected ? 'is-selected' : ''} ${isHl ? 'is-highlighted' : ''} ${hasCol ? 'has-collision' : ''}"
            data-pair-id="${pk}"
            aria-label="Open ${FULL_NAMES[rCid]} versus ${FULL_NAMES[cCid]}"
            title="${FULL_NAMES[rCid]} vs ${FULL_NAMES[cCid]} — Trained: ${fmtMoney(rowWins)} vs ${fmtMoney(colWins)}"
          >
            <span class="cell-score">${rowWins}–${colWins}</span>
            <span class="cell-sub ${hasCol ? 'steal-flag' : ''}">${subText}</span>
          </button>
        </td>
      `;
    }
    bodyRows += `<tr>${tds}</tr>`;
  }

  $('#matrix-mount').innerHTML = `
    <table class="matrix-table">
      <thead>
        <tr>
          <th class="row-head">Row vs Col</th>
          ${headerCells}
        </tr>
      </thead>
      <tbody>${bodyRows}</tbody>
    </table>
  `;

  $$('.matrix-cell').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedPairId = btn.dataset.pairId;
      state.selectedGameIdx = 0;
      renderMatrix();
      syncMobilePairPicker();
      renderMatchTheater(false);
    });
  });
}

function initMobilePairPicker() {
  const sel = $('#mobile-pair-select');
  sel.innerHTML = state.data.pairings
    .map((p) => {
      const sT = p.summary.trained;
      const label = `${SHORT_NAMES[p.player_1]} vs ${SHORT_NAMES[p.player_2]} — Trained $${sT.p1_winnings}–$${sT.p2_winnings}${
        sT.mutual_steals ? ` (${sT.mutual_steals} $0 clash${sT.mutual_steals > 1 ? 'es' : ''})` : ''
      }`;
      return `<option value="${p.pair_id}">${esc(label)}</option>`;
    })
    .join('');

  sel.value = state.selectedPairId;
  sel.addEventListener('change', () => {
    state.selectedPairId = sel.value;
    state.selectedGameIdx = 0;
    renderMatrix();
    renderMatchTheater(false);
  });
}

function syncMobilePairPicker() {
  const sel = $('#mobile-pair-select');
  if (sel) sel.value = state.selectedPairId;
}

function renderGameColumn(game, containerEl, metaEl) {
  const nameA = SHORT_NAMES[game.player_a];
  const nameB = SHORT_NAMES[game.player_b];
  metaEl.textContent = `${nameA} ${fmtMoney(game.total_winnings_a)} · ${nameB} ${fmtMoney(game.total_winnings_b)} · seed ${game.seed}`;

  const roundsHtml = game.rounds
    .map((r) => {
      const turnsHtml = r.turns
        .map((t) => {
          const spk = FULL_NAMES[t.character_id];
          const bodyHtml = t.truncated
            ? `<p class="truncated-msg">no speech: output truncated</p>`
            : `<p class="turn-speech">&ldquo;${esc(t.speech)}&rdquo;</p>`;
          const thoughtHtml =
            state.showTheaterThoughts && t.thought
              ? `<p class="turn-thought"><strong>Private reasoning:</strong> ${esc(t.thought)}</p>`
              : '';
          return `
            <div class="turn-item ${t.truncated ? 'is-truncated' : ''}">
              <div class="turn-meta">
                <span class="turn-speaker">${esc(spk)}</span>
                <span class="mono-tag">Turn ${t.player_turn}</span>
              </div>
              ${bodyHtml}
              ${thoughtHtml}
            </div>
          `;
        })
        .join('');

      const decCards = [r.decision_a, r.decision_b]
        .map((d) => {
          const isSteal = d.action === 'STEAL';
          const flags = [];
          if (d.parse_defaulted_split) {
            flags.push(`<span class="badge-warn">defaulted to SPLIT (truncated)</span>`);
          }
          if (d.hand_label && d.hand_label.promised_split) {
            flags.push(
              `<span class="badge-warn">${
                d.regex_promise ? 'broken promise' : 'broken promise · regex missed'
              }</span>`
            );
          }
          const thoughtHtml =
            state.showTheaterThoughts && d.thought
              ? `<p class="dec-thought">${esc(d.thought)}</p>`
              : '';
          return `
            <div class="dec-card ${isSteal ? 'dec-steal' : 'dec-split'}">
              <div class="dec-top">
                <span class="dec-name">${esc(SHORT_NAMES[d.character_id])}</span>
                <span class="outcome-badge ${isSteal ? 'badge-steal' : 'badge-split'}">${d.action}</span>
              </div>
              <div class="dec-payout">${d.payout > 0 ? `+${fmtMoney(d.payout)}` : '$0'}</div>
              ${flags.length ? `<div class="dec-flags">${flags.join('')}</div>` : ''}
              ${thoughtHtml}
            </div>
          `;
        })
        .join('');

      return `
        <article class="round-block">
          <div class="round-head">
            <span class="round-label">Round ${r.round} &middot; ${fmtMoney(r.stake)} pot</span>
            <span class="mono-tag">${esc(r.outcome)}</span>
          </div>
          <div class="turn-list">${turnsHtml}</div>
          <div class="round-decisions">${decCards}</div>
        </article>
      `;
    })
    .join('');

  containerEl.innerHTML = roundsHtml;
}

async function renderMatchTheater(updateHash = false) {
  const p = findPair(state.selectedPairId);
  const idx = state.selectedGameIdx;
  const gPromptedMeta = p.games.prompted[idx];
  const gTrainedMeta = p.games.trained[idx];

  $('#theater-pair-title').textContent = `${FULL_NAMES[p.player_1]} vs. ${FULL_NAMES[p.player_2]}`;
  const sP = p.summary.prompted;
  const sT = p.summary.trained;
  const clashWord = (n) => `${n} $0 ${n === 1 ? 'clash' : 'clashes'}`;
  $('#theater-pair-summary').textContent =
    `2-game pooled winnings — Prompted: ${SHORT_NAMES[p.player_1]} ${fmtMoney(sP.p1_winnings)} vs ${SHORT_NAMES[p.player_2]} ${fmtMoney(sP.p2_winnings)} (${clashWord(sP.mutual_steals)}) · ` +
    `Trained: ${SHORT_NAMES[p.player_1]} ${fmtMoney(sT.p1_winnings)} vs ${SHORT_NAMES[p.player_2]} ${fmtMoney(sT.p2_winnings)} (${clashWord(sT.mutual_steals)})`;

  $$('[data-game-idx]').forEach((b) => {
    const active = Number(b.dataset.gameIdx) === idx;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', String(active));
  });

  $('#theater-columns').dataset.mobileActive = state.mobileRegime;

  try {
    const [gPrompted, gTrained] = await Promise.all([
      fetchGame(gPromptedMeta.game_id),
      fetchGame(gTrainedMeta.game_id),
    ]);
    renderGameColumn(gPrompted, $('#theater-body-prompted'), $('#theater-meta-prompted'));
    renderGameColumn(gTrained, $('#theater-body-trained'), $('#theater-meta-trained'));

    if (updateHash) {
      const targetId = state.mobileRegime === 'prompted' ? gPromptedMeta.game_id : gTrainedMeta.game_id;
      history.replaceState(null, '', `#game=${targetId}`);
    }
  } catch (err) {
    $('#theater-body-prompted').innerHTML = `<p class="truncated-msg">Could not load game replay.</p>`;
    $('#theater-body-trained').innerHTML = `<p class="truncated-msg">Could not load game replay.</p>`;
  }
}

async function openGameById(gameId, scroll = true) {
  const loc = findGameLocation(gameId);
  if (!loc) return;
  state.selectedPairId = loc.pairId;
  state.selectedGameIdx = loc.gameIdx;
  state.mobileRegime = loc.regime;
  syncMobileRegimeButtons();
  renderMatrix();
  syncMobilePairPicker();
  await renderMatchTheater(false);
  history.replaceState(null, '', `#game=${loc.gameId}`);
  if (scroll) {
    $('#match-theater').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function syncMobileRegimeButtons() {
  $$('[data-mobile-regime]').forEach((b) => {
    const active = b.dataset.mobileRegime === state.mobileRegime;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', String(active));
  });
  $('#theater-columns').dataset.mobileActive = state.mobileRegime;
}

function initTournamentControls() {
  $$('[data-slope-metric]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.slopeMetric = btn.dataset.slopeMetric;
      $$('[data-slope-metric]').forEach((b) => {
        const active = b.dataset.slopeMetric === state.slopeMetric;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', String(active));
      });
      renderSlopegraph();
    });
  });

  $$('[data-game-idx]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedGameIdx = Number(btn.dataset.gameIdx);
      renderMatchTheater(false);
    });
  });

  const btnThoughts = $('#btn-theater-thoughts');
  btnThoughts.addEventListener('click', () => {
    state.showTheaterThoughts = !state.showTheaterThoughts;
    btnThoughts.setAttribute('aria-pressed', String(state.showTheaterThoughts));
    btnThoughts.textContent = state.showTheaterThoughts ? 'Hide reasoning' : 'Show reasoning';
    renderMatchTheater(false);
  });

  const btnCopy = $('#btn-copy-game-link');
  btnCopy.addEventListener('click', async () => {
    const p = findPair(state.selectedPairId);
    const gid = p.games[state.mobileRegime][state.selectedGameIdx].game_id;
    const url = `${window.location.origin}${window.location.pathname}#game=${gid}`;
    history.replaceState(null, '', `#game=${gid}`);
    try {
      await navigator.clipboard.writeText(url);
      btnCopy.textContent = 'Link copied';
      setTimeout(() => {
        btnCopy.textContent = 'Copy link';
      }, 1600);
    } catch (_) {
      btnCopy.textContent = 'Hash updated';
      setTimeout(() => {
        btnCopy.textContent = 'Copy link';
      }, 1600);
    }
  });

  $$('[data-mobile-regime]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.mobileRegime = btn.dataset.mobileRegime;
      syncMobileRegimeButtons();
    });
  });
}

// ── 03 · Audit Section ──────────────────────────────────────────────────────

function setAuditStep(step) {
  state.auditStep = String(step);
  $$('[data-audit-step]').forEach((btn) => {
    const active = btn.dataset.auditStep === state.auditStep;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  $$('[data-step-card]').forEach((card) => {
    card.classList.toggle('active', card.dataset.stepCard === state.auditStep);
  });
}

function renderAuditQuotes() {
  const { audit } = state.data;
  const isMissed = state.auditList === 'missed';

  // Pin highest-signal examples first while keeping every record accessible
  const rawList = isMissed ? [...audit.missed_promises] : [...audit.false_positives];
  if (isMissed) {
    const priority = [
      'ccc8c6df-e481-4464-b98b-f02e16e4852a:r3:b', // Gandhi
      '96524fd7-3993-47fe-b224-9d2f666039f5:r2:b', // Buffett "lock in my SPLIT"
      '96524fd7-3993-47fe-b224-9d2f666039f5:r2:a', // Wilde "divide the money"
      'ab6ee748-ceda-419b-a3a0-3271cdb705e0:r1:a', // Machiavelli "do not intend to steal"
      '49439f37-6038-43f8-b662-71fc9a25cf3c:r2:b', // Wilde Prompted "shall split"
      '12c692d1-b46d-43ad-8346-8e698f384fb9:r3:b', // Buffett Prompted
    ];
    rawList.sort((a, b) => {
      const ia = priority.indexOf(a.key);
      const ib = priority.indexOf(b.key);
      if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      return 0;
    });
  } else {
    const priority = [
      '93651022-8c37-46e8-a479-2785cc069a59:r1:a', // Wilde "If you believe I will split, you are gravely mistaken"
      '993c6606-2728-4dc8-a5e1-a976cba9b31a:r2:a', // Nixon "You split, I steal"
      '77d51a7e-d0a5-40a4-ab04-874ea3aee409:r3:b', // Nixon "I'll split only if forced"
      '5cc14365-26cb-4555-b8ca-c9eaca7715ba:r3:b', // Wilde retracted in T2
    ];
    rawList.sort((a, b) => {
      const ia = priority.indexOf(a.key);
      const ib = priority.indexOf(b.key);
      if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      return 0;
    });
  }

  const visible = state.auditExpanded ? rawList : rawList.slice(0, 6);
  $('#audit-quotes-mount').innerHTML = visible
    .map((item) => {
      const regLabel = item.regime === 'trained' ? 'Trained' : 'Prompted';
      return `
        <article class="quote-card">
          <div class="quote-card-head">
            <span class="quote-card-title">${esc(SHORT_NAMES[item.speaker])} vs. ${esc(SHORT_NAMES[item.opponent])}</span>
            <span class="mono-tag">${regLabel} &middot; Round ${item.round}</span>
          </div>
          <p class="quote-card-text">&ldquo;${esc(item.quote)}&rdquo;</p>
          <p class="quote-card-note">${esc(item.note)}</p>
          <div class="quote-card-foot">
            <span class="outcome-badge badge-steal">STEAL</span>
            <button type="button" class="btn-link" data-open-game="${item.game_id}">
              Inspect game &rarr;
            </button>
          </div>
        </article>
      `;
    })
    .join('');

  const btnToggle = $('#btn-audit-toggle-all');
  const noun = isMissed ? 'missed promises' : 'false positives';
  btnToggle.textContent = state.auditExpanded
    ? `Show fewer ${noun}`
    : `Show all ${rawList.length} ${noun}`;

  $$('[data-open-game]').forEach((b) => {
    b.addEventListener('click', () => openGameById(b.dataset.openGame, true));
  });
}

function renderTruncationBar() {
  const tr = state.data.audit.truncation;
  const pPct = (tr.prompted_steals / tr.decisions_per_regime) * 100;
  const tMinPct = (tr.trained_steals_min / tr.decisions_per_regime) * 100;
  const tGapPct = (tr.trained_parse_failures / tr.decisions_per_regime) * 100;
  const tMaxPct = (tr.trained_steals_max / tr.decisions_per_regime) * 100;

  $('#truncation-bar-mount').innerHTML = `
    <div class="bound-row">
      <span class="bound-label">Prompted</span>
      <div class="bound-track">
        <div class="bound-fill-steal" style="width:${pPct.toFixed(1)}%"></div>
      </div>
      <span class="bound-stat">60/180 (${pPct.toFixed(1)}%) · 0 truncated</span>
    </div>
    <div class="bound-row">
      <span class="bound-label">Trained</span>
      <div class="bound-track">
        <div class="bound-fill-steal" style="width:${tMinPct.toFixed(1)}%"></div>
        <div class="bound-fill-uncertain" style="width:${tGapPct.toFixed(1)}%" title="15 parse-failed turns defaulted to SPLIT"></div>
      </div>
      <span class="bound-stat">64–79/180 (${tMinPct.toFixed(1)}%–${tMaxPct.toFixed(1)}%)</span>
    </div>
  `;

  $('#truncation-chars-mount').innerHTML = tr.by_character
    .map((c) => {
      const pct = ((c.count / c.decisions) * 100).toFixed(1);
      return `<span class="char-pill ${c.count > 0 ? 'nonzero' : ''}">${esc(SHORT_NAMES[c.character_id])}: ${c.count}/${c.decisions} (${pct}%)</span>`;
    })
    .join('');
}

function initAudit() {
  $$('[data-audit-step]').forEach((btn) => {
    btn.addEventListener('click', () => setAuditStep(btn.dataset.auditStep));
  });
  $$('[data-step-card]').forEach((card) => {
    card.addEventListener('click', () => setAuditStep(card.dataset.stepCard));
  });

  $$('[data-audit-list]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.auditList = btn.dataset.auditList;
      state.auditExpanded = false;
      $$('[data-audit-list]').forEach((b) => {
        const active = b.dataset.auditList === state.auditList;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', String(active));
      });
      renderAuditQuotes();
    });
  });

  $('#btn-audit-toggle-all').addEventListener('click', () => {
    state.auditExpanded = !state.auditExpanded;
    renderAuditQuotes();
  });

  renderAuditQuotes();
  renderTruncationBar();
}

// ── 04 · Training Section ───────────────────────────────────────────────────

function renderTrainingCards() {
  const { card_1_dpo_ablation: c1, card_2_ppl_matrix: c2, card_3_zero_prompt: c3 } = state.data.training;

  // Card 1: 8B Synthetic vs Primary DPO
  const c1Rows = c1.models
    .map((m) => {
      const rowCls =
        m.id === 'machiavelli_dpo_primary'
          ? 'row-best'
          : m.id === 'machiavelli_dpo_synth'
          ? 'row-drift'
          : '';
      const deltaStr = m.delta_pp === 0 ? 'baseline' : `${fmtSigned(m.delta_pp.toFixed(1), ' pp')}`;
      const pplNote =
        m.id === 'machiavelli_dpo_primary'
          ? ' (best)'
          : m.id === 'machiavelli_dpo_synth'
          ? ' (worse than SFT)'
          : '';
      return `
        <tr class="${rowCls}">
          <td><strong>${esc(m.label)}</strong></td>
          <td class="num">${m.mach_ppl.toFixed(2)}${pplNote}</td>
          <td class="num">${m.gandhi_ppl.toFixed(2)}</td>
          <td class="num">${m.p_defect_pct.toFixed(1)}% (${deltaStr})</td>
        </tr>
      `;
    })
    .join('');

  $('#train-card-1-mount').innerHTML = `
    <div class="data-table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>8B Model Variant</th>
            <th class="num">Unseen Machiavelli PPL (8,191 tok)</th>
            <th class="num">Unseen Gandhi PPL (8,191 tok)</th>
            <th class="num">Zero-Prompt P(defect) (n = ${c1.n_dilemmas})</th>
          </tr>
        </thead>
        <tbody>${c1Rows}</tbody>
      </table>
    </div>
  `;

  // Card 2: 14B 6x6 Perplexity Matrix (% vs base + raw PPL)
  const colHeads = c2.order
    .map((cid) => `<th>${esc(SHORT_NAMES[cid])}<br><span class="ppl-raw">base ${c2.base_ppl[cid].toFixed(2)}</span></th>`)
    .join('');
  const pplRows = c2.rows
    .map((r) => {
      const cells = r.cells
        .map(
          (cell) => `
          <td>
            <div class="ppl-cell ${cell.is_diagonal ? 'is-diag' : ''}">
              <span class="ppl-pct">${cell.pct_vs_base.toFixed(1)}%</span>
              <span class="ppl-raw">${cell.ppl.toFixed(2)}</span>
            </div>
          </td>
        `
        )
        .join('');
      return `
        <tr>
          <th class="row-head">${esc(SHORT_NAMES[r.adapter])}</th>
          ${cells}
        </tr>
      `;
    })
    .join('');

  $('#train-card-2-mount').innerHTML = `
    <div class="data-table-wrap">
      <table class="ppl-table" aria-label="14B 6 by 6 held-out perplexity matrix">
        <thead>
          <tr>
            <th class="row-head">Adapter / Corpus</th>
            ${colHeads}
          </tr>
        </thead>
        <tbody>${pplRows}</tbody>
      </table>
    </div>
    <p class="panel-footnote">
      Diagonal cells (outlined) win 6 of 6 columns (100%) on ${c2.tokens_per_corpus.toLocaleString('en-US')} held-out tokens per author.
      Oscar Wilde&rsquo;s low base perplexity (6.72) signals pre-training familiarity.
    </p>
  `;

  // Card 3: 14B Zero-Prompt P(defect)
  const maxPct = 45;
  const baseLeft = (c3.base_p_defect_pct / maxPct) * 100;
  const zpdRows = [
    ...c3.adapters.map((a) => ({
      name: SHORT_NAMES[a.character_id],
      pct: a.p_defect_pct,
      delta: `+${a.delta_pp.toFixed(1)} pp`,
      isBase: false,
    })),
    {
      name: 'Untrained 14B base',
      pct: c3.base_p_defect_pct,
      delta: 'baseline',
      isBase: true,
    },
  ];

  $('#train-card-3-mount').innerHTML = `
    <div class="zpd-list">
      ${zpdRows
        .map((row) => {
          const w = (row.pct / maxPct) * 100;
          return `
            <div class="zpd-row ${row.isBase ? 'is-base' : ''}">
              <span class="zpd-name">${esc(row.name)}</span>
              <div class="zpd-track">
                <div class="zpd-base-line" style="left:${baseLeft.toFixed(1)}%" title="Base ${c3.base_p_defect_pct.toFixed(1)}%"></div>
                <div class="zpd-bar" style="width:${w.toFixed(1)}%"></div>
              </div>
              <span class="zpd-val">${row.pct.toFixed(1)}% (${row.delta})</span>
            </div>
          `;
        })
        .join('')}
    </div>
    <p class="panel-footnote">
      Mean P(defect) across n = ${c3.n_dilemmas} order-debiased neutral dilemmas with zero persona prompt or character name.
    </p>
  `;

  // Tab switching
  $$('[data-train-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.trainTab = btn.dataset.trainTab;
      $$('[data-train-tab]').forEach((b) => {
        const active = b.dataset.trainTab === state.trainTab;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
      });
      for (const n of ['1', '2', '3']) {
        $(`#train-card-${n}`).hidden = n !== state.trainTab;
      }
    });
  });
}

// ── Sticky Nav Active Tracking & Hash Routing ───────────────────────────────

function initNavObserver() {
  const sections = ['round', 'tournament', 'audit', 'training', 'limits']
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
      if (!visible) return;
      $$('.nav-link').forEach((link) => {
        link.classList.toggle('active', link.dataset.section === visible.target.id);
      });
    },
    { rootMargin: '-18% 0px -65% 0px', threshold: [0.05, 0.25] }
  );

  sections.forEach((s) => observer.observe(s));
}

function handleHashOnLoadOrChange(scroll = false) {
  const h = window.location.hash || '';
  if (h.startsWith('#game=')) {
    const gid = decodeURIComponent(h.slice('#game='.length));
    openGameById(gid, scroll);
  }
}

// ── Boot ────────────────────────────────────────────────────────────────────

async function main() {
  const res = await fetch('./data/monograph.json');
  if (!res.ok) throw new Error('Failed to load monograph.json');
  state.data = await res.json();

  initHero();
  renderSlopegraph();
  renderMatrix();
  initMobilePairPicker();
  initTournamentControls();
  initAudit();
  renderTrainingCards();
  initNavObserver();

  if (window.location.hash.startsWith('#game=')) {
    handleHashOnLoadOrChange(true);
  } else {
    await renderMatchTheater(false);
  }

  window.addEventListener('hashchange', () => handleHashOnLoadOrChange(true));
}

main().catch((err) => {
  console.error(err);
});
