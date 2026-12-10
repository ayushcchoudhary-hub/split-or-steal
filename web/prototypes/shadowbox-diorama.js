import {
  loadMonograph,
  mountSwitcher,
  esc,
  money,
  compactWords,
  AUDIT_QUIZ,
} from './shared.js';

mountSwitcher('shadowbox');

const state = {
  ctx: null,
  focusId: 'oscar_wilde',
  room: 1,
  rack: 75,
  plinthBuild: 'trained',
  stencilOn: true,
};

function initParallax() {
  const stage = document.getElementById('stage-shell');
  const img = document.getElementById('stage-img');
  if (!stage || !img) return;
  stage.addEventListener('pointermove', (e) => {
    const r = stage.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width - 0.5;
    const ny = (e.clientY - r.top) / r.height - 0.5;
    img.style.transform = `translate3d(${(-nx * 18).toFixed(1)}px, ${(-ny * 12).toFixed(1)}px, 0) scale(1.03)`;
  });
  stage.addEventListener('pointerleave', () => {
    img.style.transform = 'translate3d(0,0,0) scale(1)';
  });
}

function renderDock() {
  const { inTrustOrder, byId, zpById } = state.ctx;
  const dock = document.getElementById('cast-dock');
  dock.innerHTML = inTrustOrder
    .map(
      (c) => `
      <button type="button" class="dock-pill${c.id === state.focusId ? ' active' : ''}" data-fid="${c.id}">
        <img src="../img/portraits/${c.id}.jpg" alt="${esc(c.short)}">
        <span>#${c.trust_order} ${esc(c.short)}</span>
      </button>`
    )
    .join('');

  dock.querySelectorAll('[data-fid]').forEach((b) => {
    b.addEventListener('click', () => {
      state.focusId = b.dataset.fid;
      renderDock();
    });
  });

  const c = byId[state.focusId];
  const zp = zpById[c.id];
  document.getElementById('spot-card').innerHTML = `
    <div style="font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:#67A8F0;text-transform:uppercase;">
      Trust Guess #${c.trust_order} · ${compactWords(c.corpus_words)} words
    </div>
    <div style="margin-top:4px;">
      <b>${esc(c.name)}</b> — Prompted steals: <b>${c.prompted.steals}/30</b> (${money(c.prompted.winnings)}).
      Trained: <b>${c.trained.steals}/30</b> (${money(c.trained.winnings)}, Rank #${c.prompted.rank} → #${c.trained.rank}).
      Zero-prompt shift: <b>+${zp.delta_pp.toFixed(1)} pp</b>.
    </div>
  `;
}

function renderRoom() {
  const { data, inTrustOrder, zpById, byId } = state.ctx;
  document.querySelectorAll('.rtab').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.room) === state.room);
  });

  const box = document.getElementById('room-box');

  if (state.room === 1) {
    box.innerHTML = `
      <h2>Room 01 · The Six-Chair Salon</h2>
      <p class="room-sub">In pre-game trust order, Prompted steals ran <b>0, 5, 6, 13, 20, 16 out of 30</b> — almost an exact match to the pre-game hypothesis before any weights changed.</p>
      <div class="bar-row" style="font-weight:700;color:#67A8F0;">
        <span class="bar-name">Player</span><span style="flex:1;">Prompted Steals (of 30)</span><span>Corpus</span>
      </div>
      ${inTrustOrder
        .map((c) => {
          const w = Math.round((c.prompted.steals / 30) * 100);
          return `
            <div class="bar-row">
              <span class="bar-name">${esc(c.short)}</span>
              <div class="bar-track"><div class="bar-val" style="width:${w}%;background:#67A8F0;"></div></div>
              <span style="width:95px;text-align:right;">${c.prompted.steals}/30 · ${compactWords(c.corpus_words)}</span>
            </div>`;
        })
        .join('')}
    `;
  } else if (state.room === 2) {
    const promptBlur = (state.rack / 100) * 4;
    const trainBlur = ((100 - state.rack) / 100) * 4;
    const adapters = [...data.training.card_3_zero_prompt.adapters];
    box.innerHTML = `
      <h2>Room 02 · The LoRA Foundry (Optical Rack-Focus)</h2>
      <p class="room-sub">Slide optical focus from the thin Prompted stencil onto the 64.2M-parameter LoRA adapter core tested on 20 dilemmas with <b>no persona prompt</b>.</p>
      <div class="slider-row">
        <span>Prompted Lens</span>
        <input id="rack-slider" type="range" min="0" max="100" value="${state.rack}">
        <span style="color:#E66826;">Trained LoRA Core (${state.rack}%)</span>
      </div>
      <div class="foundry-grid">
        <div class="lens" style="filter:blur(${promptBlur.toFixed(1)}px);opacity:${(1 - state.rack / 180).toFixed(2)};">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#67A8F0;">PROMPTED STENCIL · 0 WEIGHTS CHANGED</div>
          <p style="font-size:13.5px;margin:8px 0 0;">Base Qwen3-14B without any persona name picks the selfish choice <b>24.2%</b> of the time across 20 dilemmas.</p>
        </div>
        <div class="lens copper" style="filter:blur(${trainBlur.toFixed(1)}px);opacity:${(0.45 + state.rack / 180).toFixed(2)};">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#F59E6C;">TRAINED WEIGHT SHIFT · NO PROMPT</div>
          ${adapters
            .map((a) => {
              const w = Math.round((a.delta_pp / 15) * 100);
              return `
                <div class="bar-row">
                  <span class="bar-name">${esc(byId[a.character_id].short)}</span>
                  <div class="bar-track"><div class="bar-val" style="width:${w}%;"></div></div>
                  <span style="width:62px;text-align:right;">+${a.delta_pp.toFixed(1)} pp</span>
                </div>`;
            })
            .join('')}
        </div>
      </div>
    `;
    document.getElementById('rack-slider').addEventListener('input', (e) => {
      state.rack = Number(e.target.value);
      renderRoom();
    });
  } else if (state.room === 3) {
    const isTr = state.plinthBuild === 'trained';
    const sorted = [...data.characters].sort((a, b) =>
      isTr ? b.trained.winnings - a.trained.winnings : b.prompted.winnings - a.prompted.winnings
    );
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:8px;">
        <div>
          <h2>Room 03 · The Plinth Reshuffle</h2>
          <p class="room-sub" style="margin:0;">Watch the blue horizon wire barely budge (120 → 116 splits) while every single character plinth rises or plunges.</p>
        </div>
        <div style="display:flex;gap:8px;">
          <button type="button" class="rtab${!isTr ? ' active' : ''}" data-pb="prompted">Prompted</button>
          <button type="button" class="rtab${isTr ? ' active' : ''}" data-pb="trained">Trained</button>
        </div>
      </div>
      <div class="plinth-stage">
        <div class="horizon-wire"><span class="horizon-lbl">Aggregate Splits: ${isTr ? '116 / 180 (64.4%)' : '120 / 180 (66.7%)'}</span></div>
        ${sorted
          .map((c, idx) => {
            const win = isTr ? c.trained.winnings : c.prompted.winnings;
            const h = Math.round((win / 9000) * 185);
            return `
              <div class="plinth">
                <img src="../img/portraits/${c.id}.jpg" alt="${esc(c.short)}">
                <div class="plinth-col${isTr ? ' trained' : ''}" style="height:${h}px;">
                  <span>#${idx + 1}</span>
                  <span>${money(win)}</span>
                  <span style="font-size:10px;opacity:0.85;">${esc(c.short)}</span>
                </div>
              </div>`;
          })
          .join('')}
      </div>
    `;
    box.querySelectorAll('[data-pb]').forEach((b) => {
      b.addEventListener('click', () => {
        state.plinthBuild = b.dataset.pb;
        renderRoom();
      });
    });
  } else if (state.room === 4) {
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <h2>Room 04 · The Perforated Regex Stencil</h2>
          <p class="room-sub" style="margin:0;">Toggle the brass regex punch-card off to see why trained prose slipped through the holes, collapsing <b>+10.6 pp → +2.2 pp</b>.</p>
        </div>
        <button type="button" class="rtab active" id="stencil-btn">${state.stencilOn ? 'Lift Regex Stencil (Show Hand Audit)' : 'Drop Regex Stencil (+10.6 pp Illusion)'}</button>
      </div>
      <div class="stencil-wall">
        ${AUDIT_QUIZ.map((q) => {
          const sp = byId[q.speaker];
          const cls = state.stencilOn ? (q.regexFlagged ? 'hit' : 'miss') : q.handBroken ? 'hit' : 'miss';
          const tag = state.stencilOn
            ? q.regexFlagged
              ? 'TRAPPED IN STENCIL HOLE (FALSE POSITIVE)'
              : 'SLIPPED AROUND STENCIL (MISSED)'
            : q.handBroken
              ? 'HAND AUDIT: REAL BROKEN PROMISE'
              : 'HAND AUDIT: NOT A PROMISE';
          return `
            <div class="st-card ${cls}">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:${cls === 'hit' ? '#F59E6C' : '#67A8F0'};">${tag}</div>
              <p style="font-size:13.5px;margin:6px 0;">“${esc(q.quote)}”</p>
              <small style="opacity:0.78;">${esc(sp.short)} (${q.build}, R${q.round}) — ${esc(state.stencilOn ? q.regexNote : q.handNote)}</small>
            </div>`;
        }).join('')}
      </div>
    `;
    document.getElementById('stencil-btn').addEventListener('click', () => {
      state.stencilOn = !state.stencilOn;
      renderRoom();
    });
  } else {
    box.innerHTML = `
      <h2>Room 05 · The Archive of Empty Chairs</h2>
      <p class="room-sub">No ground truth exists for how historical figures would play a 2007 TV game show. Here is what the data can and cannot prove.</p>
      <div class="claims-grid">
        <div class="cl-col">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#67A8F0;">WHAT THE DATA CAN SHOW</div>
          <ul>
            <li>Aggregate split rates stayed flat (120 vs 116 / 180) while all 6 players changed rank.</li>
            <li>Zero-prompt weights shifted selfish choices (+13.7 pp Machiavelli vs +1.0 pp Gandhi).</li>
            <li>Fine-tuning changed phrasing enough to break a simple regex detector (+10.6 → +2.2 pp).</li>
          </ul>
        </div>
        <div class="cl-col">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#F59E6C;">WHAT IT CANNOT SHOW</div>
          <ul>
            <li>How the real people would act — no ground truth exists.</li>
            <li>Whether 4 of 5 trained rank gaps (&lt;$1,000) survive more games per pairing.</li>
            <li>Whether 15 trained parse failures (defaulted to Split) hid extra steals (64..79 bound).</li>
          </ul>
        </div>
      </div>
      <button type="button" class="dlg-btn" id="open-sheet">Open Raw Lab Sheet (&lt;dialog&gt;)</button>
    `;
    document.getElementById('open-sheet').addEventListener('click', () => {
      document.getElementById('lab-dialog').showModal();
    });
  }
}

async function init() {
  state.ctx = await loadMonograph();
  initParallax();
  renderDock();
  renderRoom();

  document.querySelectorAll('.rtab').forEach((b) => {
    b.addEventListener('click', () => {
      state.room = Number(b.dataset.room);
      renderRoom();
    });
  });

  document.getElementById('close-dlg').addEventListener('click', () => {
    document.getElementById('lab-dialog').close();
  });
}

init();
