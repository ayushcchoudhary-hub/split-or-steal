// Playwright QA gate for the Split or Steal site (Section E.3 to E.6).
// Usage: NODE_PATH=<dir with playwright> node tools/qa/site_gate.mjs
// Serves web/ with the vercel.json headers, runs 3 viewports x 2 themes, prints one line per assertion.

import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const WEB = path.join(ROOT, 'web');
const PORT = Number(process.env.SOS_PORT || 8765);
const BASE = `http://127.0.0.1:${PORT}/`;
const SHOTS = process.env.SOS_SHOTS || '/tmp/sos-sprint4-qa';
fs.mkdirSync(SHOTS, { recursive: true });
const GAME_FILES = fs.readdirSync(path.join(WEB, 'data', 'games')).filter((f) => f.endsWith('.json'));
const INDEX = JSON.parse(fs.readFileSync(path.join(WEB, 'data', 'replay_index.json'), 'utf8'));

const results = [];
function check(n, run, name, ok, detail = '') {
  results.push({ n, run, name, ok: Boolean(ok), detail: ok ? '' : String(detail).slice(0, 600) });
}

const RUNS = [
  { name: '1440x900-light', viewport: { width: 1440, height: 900 }, dark: false },
  { name: '1440x900-dark', viewport: { width: 1440, height: 900 }, dark: true },
  { name: '1280x800-light', viewport: { width: 1280, height: 800 }, dark: false },
  { name: '1280x800-dark', viewport: { width: 1280, height: 800 }, dark: true },
  { name: '390x844-light', viewport: { width: 390, height: 844 }, dark: false, mobile: true },
  { name: '390x844-dark', viewport: { width: 390, height: 844 }, dark: true, mobile: true },
  { name: '360x780-light', viewport: { width: 360, height: 780 }, dark: false, mobile: true },
  { name: '360x780-dark', viewport: { width: 360, height: 780 }, dark: true, mobile: true },
];

const JARGON = ['Sprint', 'ADR', 'Simile', 'CU', 'CUs', 'cpt_sft_dpo', 'prompt_only', 'regime', 'bootstrap', 'CI', 'pp', 'n=5', 'fixed-opponent', 'P(T>P)', 'dpo_primary', 'gandhi_218k'];
const FILLER = ['delve', 'tapestry', 'testament to', 'landscape', 'seamless', 'robust', 'crucial', 'pivotal', 'game-changer', 'groundbreaking', 'unleash', 'unlock', 'deep dive', 'dive into', "in today's", "it's worth noting", 'it is worth noting', 'moreover', 'furthermore', 'additionally', 'in conclusion', 'navigate the', 'realm', 'elevate', 'harness', 'underscore', 'utilize', 'plethora', 'myriad', 'paradigm', 'synergy', 'holistic', 'cutting-edge', 'state-of-the-art', 'not just', 'not only', 'more than just', 'at its core', 'the real story', 'let that sink in'];
const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const wordRe = (w, flags = '') => new RegExp(`(?<![A-Za-z0-9_])${reEsc(w)}(?![A-Za-z0-9_])`, flags);

// ── page helpers (run inside the page) ──────────────────────────────────────

const EXCLUDED = '[data-verbatim], .rp-body, .insp-list, #rubric-mount';

async function snapshot(page) {
  return page.evaluate((EX) => {
    const hide = (sel) => {
      const st = document.createElement('style');
      st.textContent = sel
        .split(',')
        .map((s) => `${s.trim()}{display:none!important}`)
        .join('\n');
      document.head.appendChild(st);
      return st;
    };
    const read = (extra) => {
      const st = hide(extra ? `${EX}, ${extra}` : EX);
      const t = document.body.innerText;
      st.remove();
      return t;
    };
    const attrs = [];
    document.querySelectorAll('[alt],[aria-label],[title],[data-tip],[placeholder]').forEach((el) => {
      if (el.closest(EX)) return;
      ['alt', 'aria-label', 'title', 'data-tip', 'placeholder'].forEach((a) => {
        const v = el.getAttribute(a);
        if (v) attrs.push({ v, drift: Boolean(el.closest('#f-drift s')) && a === 'aria-label' });
      });
    });
    document.querySelectorAll('svg title').forEach((t) => attrs.push({ v: t.textContent, drift: false }));
    const metas = [...document.querySelectorAll('meta[name="description"], meta[property="og:description"], meta[name="twitter:description"], meta[property="og:title"], meta[name="twitter:title"]')].map(
      (m) => m.content
    );
    return {
      text: read(''),
      noRank: read('#held, #dropped, #takeaways, #f-reveal, #eval-appendix'),
      noRevenge: read('#held, #dropped, #predictions, #player-cards [data-player="gandhi"]'),
      noDriftS: read('#f-drift s'),
      attrs,
      metas,
    };
  }, EXCLUDED);
}

async function waitReplay(page) {
  await page.waitForFunction(() => {
    const cols = document.querySelector('#rp-cols');
    const single = cols && cols.dataset.single === 'true';
    const a = document.querySelector('#rp-body-prompted .round');
    const b = document.querySelector('#rp-body-trained .round');
    return a && (single || b);
  }, null, { timeout: 8000 });
}

async function clickJS(page, sel) {
  await page.evaluate((s) => document.querySelector(s).click(), sel);
}

// ── one run ─────────────────────────────────────────────────────────────────

async function runOne(browser, R) {
  const ctx = await browser.newContext({ viewport: R.viewport, isMobile: Boolean(R.mobile), hasTouch: Boolean(R.mobile), deviceScaleFactor: 1 });
  const consoleBad = [];
  const netBad = [];
  const foreign = [];
  const watch = (page) => {
    page.on('console', (m) => {
      if (m.type() === 'error' || m.type() === 'warning') consoleBad.push(`${m.type()}: ${m.text()}`);
    });
    page.on('pageerror', (e) => consoleBad.push(`pageerror: ${e.message}`));
    page.on('requestfailed', (r) => netBad.push(`failed ${r.url()} ${r.failure() && r.failure().errorText}`));
    page.on('response', (r) => {
      if (r.status() >= 400) netBad.push(`${r.status()} ${r.url()}`);
    });
    page.on('request', (r) => {
      const u = r.url();
      if (!u.startsWith(BASE) && !u.startsWith('data:')) foreign.push(u);
    });
  };
  const page = await ctx.newPage();
  watch(page);
  await page.goto(BASE);
  await page.waitForSelector('html[data-ready="true"]', { timeout: 15000 });
  await waitReplay(page);
  if (R.dark) {
    await page.click('#theme-toggle');
    check(20, R.name, 'dark theme on via #theme-toggle', await page.evaluate(() => document.documentElement.classList.contains('dark')));
  }

  // ── E.4 number integrity and spot assertions ──
  const nCount = await page.evaluate(() => document.querySelectorAll('[data-n]').length);
  check(18, R.name, `at least 60 [data-n] elements (${nCount}), all resolve`, nCount >= 60 && !consoleBad.some((l) => l.includes('Ledger path not found')));
  const spot = await page.evaluate(() => {
    const t = (s) => (document.querySelector(s) ? document.querySelector(s).textContent : '');
    const held = document.querySelectorAll('#held tbody tr');
    const chips = [...document.querySelectorAll('#held tbody td:last-child .tag')].map((c) => c.textContent);
    const mount = document.querySelector('#rank-mount .rank-wide');
    const names = mount ? [...mount.querySelectorAll('.rk-name')].map((n) => n.textContent) : [];
    const tall = [...document.querySelectorAll('#rank-mount .rk-row .rk-top b')].map((n) => n.textContent);
    return {
      h1: t('h1'),
      totals: t('#totals'),
      heldRows: held.length,
      chips,
      names,
      tall,
      rank: t('#rank-mount'),
      x2: t('#x2-out'),
      c4: t('#check-4'),
      c4chips: document.querySelectorAll('#c4-games .ch').length,
      c4steals: document.querySelectorAll('#c4-games .ch.x').length,
      mnP: document.querySelectorAll('#mn-wall-p .wcol').length,
      mnT: document.querySelectorAll('#mn-wall-t .wcol').length,
      drawersClosed: ['#drawer-rerun', '#drawer-replay', '#drawer-limits', '#drawer-roadmap', '#drawer-players', '#drawer-controls'].every((s) => !document.querySelector(s).open),
      controls: t('#f-second-cast'),
      gandhiBars: document.querySelectorAll('#np-bars .bar').length,
      drift: t('#drift-steps'),
    };
  });
  const order = ['Wilde', 'Machiavelli', 'Nixon', 'Buffett', 'Van Gogh', 'Gandhi'];
  check(19, R.name, 'h1 asks whether training changes play', spot.h1.includes('change how it plays') && spot.h1.includes('mattered more'));
  check(19, R.name, '#totals numbers', ['267', '238', '36', '52', '$92,700', '$90,500'].every((s) => spot.totals.includes(s)), spot.totals);
  check(19, R.name, '#held 10 rows, 4 Held chips, 6 others', spot.heldRows === 10 && spot.chips.filter((c) => c.includes('Held')).length === 4 && spot.chips.filter((c) => !c.includes('Held')).length === 6, spot.chips.join('|'));
  check(19, R.name, '#rank-mount order and changes', JSON.stringify(spot.names) === JSON.stringify(order) && JSON.stringify(spot.tall) === JSON.stringify(order) && ['+$158', '-$114', '-$142', '+$106', '-$58', '-$38'].every((s) => spot.rank.includes(s)), `${spot.names} / ${spot.tall}`);
  check(19, R.name, '#x2-out default 16.0% 16.1% 23.1%', ['16.0%', '16.1%', '23.1%'].every((s) => spot.x2.includes(s)), spot.x2);
  check(19, R.name, '#check-4 values and 60 chips, 2 steals', ['25.1%', '25.5%', '25.9%'].every((s) => spot.c4.includes(s)) && spot.c4chips === 60 && spot.c4steals === 2, `${spot.c4chips}/${spot.c4steals}`);
  check(19, R.name, 'Machiavelli-Nixon 5v5 wall and drawers closed by default', spot.mnP === 5 && spot.mnT === 5 && spot.drawersClosed, `${spot.mnP}/${spot.mnT}/${spot.drawersClosed}`);
  check(19, R.name, 'chapter 06: 4 Gandhi bars and the second-cast table', spot.gandhiBars === 4 && ['59.3%', '52.9%', '79.6%', '73.8%', '54.9%', '48.0%', '76.2%', '-0.7', '-3.6'].every((s) => spot.controls.includes(s)), spot.controls.slice(0, 200));
  check(19, R.name, '#drift-steps numbers', ['142', '99', '30', '35', '+1.1 points'].every((s) => spot.drift.includes(s)), spot.drift);

  // ── E.5 screenshots (default state) ──
  const tag = R.name;
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(150);
  // Load every lazy image first so the full-page shot is complete.
  await page.evaluate(async () => {
    const h = document.documentElement.scrollHeight;
    for (let y = 0; y < h; y += window.innerHeight * 0.8) {
      window.scrollTo({ top: y, behavior: 'instant' });
      await new Promise((r) => setTimeout(r, 60));
    }
    window.scrollTo(0, 0);
  });
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOTS, `${tag}-full.png`), fullPage: true });
  await page.evaluate(() => {
    document.documentElement.style.scrollBehavior = 'auto';
    const st = document.createElement('style');
    st.id = 'qa-hide-top';
    st.textContent = '.top{visibility:hidden!important}';
    document.head.appendChild(st);
  });
  for (const sel of ['#f-walkthrough', '#f-rank', '#f-2x2', '#count', '#f-bridge', '#f-reveal', '#f-cast', '#totals', '#f-stage', '#f-noprompt', '#f-second-cast', '#f-voice', '#prereg']) {
    await page.locator(sel).screenshot({ path: path.join(SHOTS, `${tag}-${sel.slice(1)}.png`) });
  }
  await page.evaluate(() => (document.querySelector('#drawer-players').open = true));
  for (const sel of ['#player-cards', '#moments-mount']) {
    await page.locator(sel).screenshot({ path: path.join(SHOTS, `${tag}-${sel.slice(1)}.png`) });
  }
  await page.evaluate(() => (document.querySelector('#drawer-players').open = false));
  await page.evaluate(() => (document.querySelector('#drawer-controls').open = true));
  await page.waitForSelector('#controls-body .t2-card', { timeout: 8000 });
  await page.locator('#drawer-controls').screenshot({ path: path.join(SHOTS, `${tag}-drawer-controls.png`) });
  await page.evaluate(() => (document.querySelector('#drawer-controls').open = false));
  await clickJS(page, '#tab-4');
  await page.locator('#f-checks').screenshot({ path: path.join(SHOTS, `${tag}-check-4.png`) });
  await clickJS(page, '#tab-3');
  await page.locator('#f-checks').screenshot({ path: path.join(SHOTS, `${tag}-check-3.png`) });
  await clickJS(page, '#tab-2');
  await page.locator('#f-checks').screenshot({ path: path.join(SHOTS, `${tag}-check-2.png`) });
  await clickJS(page, '#tab-1');
  await clickJS(page, '#btn-reveal');
  await page.locator('#f-reveal').screenshot({ path: path.join(SHOTS, `${tag}-f-reveal-open.png`) });
  await clickJS(page, '#f-reveal .fh [data-xs="compare5"]');
  await page.locator('#f-reveal').screenshot({ path: path.join(SHOTS, `${tag}-f-reveal-compare5.png`) });
  await clickJS(page, '#f-reveal .fh [data-xs="trained"]');
  await clickJS(page, '#btn-reveal');
  await page.evaluate(() => document.querySelector('#qa-hide-top').remove());

  // ── E.5 layout ──
  const overflow = await page.evaluate(async () => {
    const out = [];
    const test = (where) => {
      if (document.documentElement.scrollWidth > window.innerWidth) out.push(`${where}: ${document.documentElement.scrollWidth} > ${window.innerWidth}`);
    };
    window.scrollTo(0, 0);
    test('top');
    for (const id of ['players', 'game', 'builds', 'checks', 'results', 'controls', 'limits']) {
      document.getElementById(id).scrollIntoView();
      await new Promise((r) => setTimeout(r, 40));
      test(id);
    }
    return out;
  });
  check(22, R.name, 'no horizontal page overflow at top and each chapter', overflow.length === 0, overflow.join('; '));
  const overflowOpen = await page.evaluate(async () => {
    document.querySelectorAll('details').forEach((d) => (d.open = true));
    for (let i = 0; i < 80 && !document.querySelector('#controls-body .t2-card'); i += 1) await new Promise((r) => setTimeout(r, 50));
    const out = document.documentElement.scrollWidth > window.innerWidth ? [`${document.documentElement.scrollWidth} > ${window.innerWidth}`] : [];
    document.querySelectorAll('details').forEach((d) => (d.open = false));
    return out;
  });
  check(22, R.name, 'no horizontal page overflow with every drawer open', overflowOpen.length === 0, overflowOpen.join('; '));

  const boxes = await page.evaluate(() => {
    const bad = [];
    const sels = ['.frame', '.fb', '.tile', '.card', '.pt', '.x2-cell', '.rk-row', '.wall', '.chips', '.held', '.pcard'];
    document.querySelectorAll(sels.join(',')).forEach((el) => {
      if (!el.checkVisibility() || el.closest('.gridscroll, .tscroll')) return;
      if (el.scrollWidth > el.clientWidth + 1) bad.push(`${el.className || el.id} ${el.id ? `#${el.id}` : ''} ${el.scrollWidth}>${el.clientWidth}`);
    });
    return bad;
  });
  check(23, R.name, 'no element overflows its frame', boxes.length === 0, boxes.slice(0, 8).join('; '));

  const imgs = await page.evaluate(async () => {
    const h = document.documentElement.scrollHeight;
    for (let y = 0; y < h; y += window.innerHeight * 0.7) {
      window.scrollTo({ top: y, behavior: 'instant' });
      await new Promise((r) => setTimeout(r, 50));
    }
    await new Promise((r) => setTimeout(r, 500));
    return [...document.images].filter((i) => i.checkVisibility() && i.getBoundingClientRect().width > 0 && !(i.complete && i.naturalWidth > 0)).map((i) => i.src);
  });
  check(24, R.name, 'every rendered image loaded', imgs.length === 0, imgs.join(', '));

  await page.evaluate(() => {
    document.documentElement.style.scrollBehavior = 'auto';
  });
  const contrast = await page.evaluate(async () => {
    const parse = (c) => {
      if (!c || c === 'transparent' || c === 'none') return null;
      let m = c.match(/rgba?\(([^)]+)\)/);
      if (m) {
        const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number);
        return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
      }
      m = c.match(/color\(srgb ([^)]+)\)/);
      if (m) {
        const p = m[1].split(/[ /]+/).filter(Boolean).map(Number);
        return { r: p[0] * 255, g: p[1] * 255, b: p[2] * 255, a: p.length > 3 ? p[3] : 1 };
      }
      return 'unknown';
    };
    const over = (top, bot) => ({ r: top.r * top.a + bot.r * (1 - top.a), g: top.g * top.a + bot.g * (1 - top.a), b: top.b * top.a + bot.b * (1 - top.a), a: 1 });
    const lum = (c) => {
      const f = (v) => {
        v /= 255;
        return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
      };
      return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
    };
    const ratio = (a, b) => {
      const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
      return (x + 0.05) / (y + 0.05);
    };
    const pageBg = parse(getComputedStyle(document.body).backgroundColor);
    const bad = [];
    let tested = 0;
    const roots = ['#f-2x2', '#check-4', '#f-drift', '#rank-mount', '#mn-wall-p', '#mn-wall-t', '#f-noprompt', '#f-second-cast', '#f-voice'];
    const views = {};
    // Show the hidden panels so their text can be measured.
    document.querySelector('#tab-4').click();
    document.querySelector('#f-reveal .fh [data-xs="compare5"]').click();
    await new Promise((r) => setTimeout(r, 900));
    roots.forEach((sel) => {
      const root = document.querySelector(sel);
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        if (!node.textContent.trim()) continue;
        const el = node.parentElement;
        if (!el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const rect = [...range.getClientRects()].find((r) => r.width > 1 && r.height > 1);
        if (!rect) continue;
        const cx = rect.left + Math.min(rect.width / 2, 6);
        const cy = rect.top + rect.height / 2;
        if (cy < 60 || cy > window.innerHeight - 10) {
          window.scrollBy({ top: cy - window.innerHeight / 2, behavior: 'instant' });
        }
        const r2 = [...range.getClientRects()].find((r) => r.width > 1 && r.height > 1);
        const x = r2.left + Math.min(r2.width / 2, 6);
        const y = r2.top + r2.height / 2;
        const stack = document.elementsFromPoint(x, y);
        const layers = [];
        let unknown = false;
        for (const s of stack) {
          if (s instanceof SVGElement) {
            if (!['rect', 'circle'].includes(s.tagName)) continue;
            const f = parse(getComputedStyle(s).fill);
            if (f && f !== 'unknown') {
              f.a *= Number(getComputedStyle(s).fillOpacity || 1);
              layers.push(f);
              if (f.a >= 1) break;
            }
            continue;
          }
          const cs = getComputedStyle(s);
          if (cs.backgroundImage && cs.backgroundImage !== 'none' && !s.matches('.xs-plane, .rk-mini')) unknown = true;
          const b = parse(cs.backgroundColor);
          if (b === 'unknown') unknown = true;
          if (b && b !== 'unknown' && b.a > 0) {
            layers.push(b);
            if (b.a >= 1) break;
          }
        }
        if (unknown) continue;
        let bg = { ...pageBg };
        for (let i = layers.length - 1; i >= 0; i -= 1) bg = over(layers[i], bg);
        const isSvg = el instanceof SVGElement;
        const cs = getComputedStyle(el);
        let fg = parse(isSvg ? cs.fill : cs.color);
        if (!fg || fg === 'unknown') continue;
        let op = 1;
        for (let a = el; a; a = a.parentElement) op *= Number(getComputedStyle(a).opacity);
        fg = over({ ...fg, a: fg.a * op }, bg);
        const size = parseFloat(cs.fontSize) * (isSvg ? (el.ownerSVGElement.getBoundingClientRect().width / el.ownerSVGElement.viewBox.baseVal.width || 1) : 1);
        const bold = Number(cs.fontWeight) >= 700;
        const need = size >= 24 || (bold && size >= 18.66) ? 3 : 4.5;
        const got = ratio(fg, bg);
        tested += 1;
        if (got < need) bad.push(`${sel} "${node.textContent.trim().slice(0, 30)}" ${got.toFixed(2)} < ${need}`);
      }
    });
    document.querySelector('#tab-1').click();
    document.querySelector('#f-reveal .fh [data-xs="trained"]').click();
    return { bad, tested };
  });
  check(25, R.name, `text contrast in new components (${contrast.tested} text nodes)`, contrast.bad.length === 0 && contrast.tested > 100, contrast.bad.slice(0, 8).join('; '));

  if (R.mobile) {
    const taps = await page.evaluate(() => {
      const targets = [...document.querySelectorAll('button, .pill, a.st, .gbtn, .wcol')].filter((e) => e.checkVisibility() && e.getBoundingClientRect().width > 0);
      const others = [...document.querySelectorAll('a[href], button, select, summary, input, [tabindex]')].filter((e) => e.checkVisibility() && e.getBoundingClientRect().width > 0);
      const bad = [];
      targets.forEach((t) => {
        const r = t.getBoundingClientRect();
        if (r.width >= 40 && r.height >= 40) return;
        const near = others.some((o) => {
          if (o === t || o.contains(t) || t.contains(o)) return false;
          const q = o.getBoundingClientRect();
          return q.left < r.right + 8 && q.right > r.left - 8 && q.top < r.bottom + 8 && q.bottom > r.top - 8;
        });
        if (near) bad.push(`${t.tagName.toLowerCase()}.${String(t.className).split(' ')[0]} "${(t.textContent || '').trim().slice(0, 24)}" ${Math.round(r.width)}x${Math.round(r.height)}`);
      });
      return bad;
    });
    check(26, R.name, 'tap targets 40px or 8px clear', taps.length === 0, `${taps.length}: ${taps.slice(0, 10).join('; ')}`);
  }

  // ── E.3 copy lint over every state ──
  const snaps = [];
  await page.evaluate(() => document.querySelectorAll('details').forEach((d) => (d.open = true)));
  await page.waitForSelector('#controls-body .t2-card', { timeout: 8000 });
  snaps.push(await snapshot(page));
  const base0 = snaps[0];
  for (const n of ['1', '2', '3', '4']) {
    await clickJS(page, `#tab-${n}`);
    snaps.push(await snapshot(page));
  }
  await clickJS(page, '#f-reveal .fh [data-xs="trained"]');
  await clickJS(page, '[data-guess="both"]');
  await clickJS(page, '#btn-reveal');
  snaps.push(await snapshot(page));
  await clickJS(page, '#f-reveal .fh [data-xs="compare5"]');
  snaps.push(await snapshot(page));
  await page.evaluate(() => {
    document.querySelectorAll('.pcard[data-open="false"] .pc-toggle').forEach((b) => b.click());
    document.querySelectorAll('[data-moment-thought]').forEach((b) => b.click());
  });
  snaps.push(await snapshot(page));
  const x2texts = [];
  for (const p of ['room', 'mach', 'wilde']) {
    await clickJS(page, `[data-x2-preset="${p}"]`);
    x2texts.push(await page.textContent('#f-2x2'));
  }
  const players = await page.evaluate(() => [...document.querySelectorAll('[data-x2-player]')].map((b) => b.dataset.x2Player));
  for (const pl of players) {
    for (const m of ['avg', 'steal', 'mutual']) {
      await clickJS(page, `[data-x2-player="${pl}"]`);
      await clickJS(page, `[data-x2-metric="${m}"]`);
      x2texts.push(await page.evaluate(() => document.querySelector('#f-2x2').innerText));
    }
  }
  for (const set of ['rerun', 'mixed', 'first', 'control']) {
    await clickJS(page, `[data-set="${set}"]`);
    await waitReplay(page);
    snaps.push(await snapshot(page));
  }
  await clickJS(page, '[data-set="rerun"]');
  await waitReplay(page);
  await clickJS(page, '#rpn-show');
  for (const k of ['missed', 'wrong', 'all']) {
    await clickJS(page, `[data-insp="${k}"]`);
    snaps.push(await snapshot(page));
  }
  const union = [...snaps.map((s) => s.text), ...x2texts, ...snaps.flatMap((s) => s.attrs.map((a) => a.v)), ...base0.metas].join('\n');
  const bad10 = ['—', '–', ';'].filter((c) => union.includes(c));
  const where10 = bad10.map((c) => {
    const i = union.indexOf(c);
    return JSON.stringify(union.slice(Math.max(0, i - 50), i + 20));
  });
  check(10, R.name, 'no em dash, en dash or semicolon in rendered copy', bad10.length === 0, where10.join(' | '));
  const jargon = JARGON.filter((w) => (/^[A-Za-z_]+$/.test(w) ? wordRe(w).test(union) : union.includes(w)));
  check(11, R.name, 'no internal jargon', jargon.length === 0, jargon.join(', '));
  const filler = FILLER.filter((w) => wordRe(w, 'i').test(union));
  check(12, R.name, 'no banned filler', filler.length === 0, filler.join(', '));
  const ffBold = await page.evaluate(() => {
    const tags = document.querySelectorAll('.ff b, .ff strong').length;
    const heavy = [...document.querySelectorAll('.ff *')].filter((e) => !e.closest('.lab') && Number(getComputedStyle(e).fontWeight) >= 600 && e.textContent.trim());
    return { tags, heavy: heavy.map((e) => e.tagName + ':' + e.textContent.slice(0, 20)) };
  });
  check(13, R.name, 'no bold in frame footers', ffBold.tags === 0 && ffBold.heavy.length === 0, `${ffBold.tags} ${ffBold.heavy.join(', ')}`);
  const living = [];
  for (const m of union.matchAll(/Buffett/g)) {
    const win = union.slice(Math.max(0, m.index - 80), m.index + 87);
    if (/\b(late|dead|died|deceased|passed away)\b/i.test(win)) living.push(win);
  }
  for (const m of union.matchAll(/all six/gi)) {
    const win = union.slice(Math.max(0, m.index - 40), m.index + 47);
    if (/\b(dead|died|late)\b/i.test(win)) living.push(win);
  }
  check(14, R.name, 'living-person rule', living.length === 0, living.join(' | '));
  const count143 = (t) => (t.match(/14\.3/g) || []).length;
  const g143 = snaps.every((s) => count143(s.text) <= 1) && count143(base0.text) === 1 && snaps.every((s) => count143(s.noDriftS) === 0);
  const a143 = snaps.flatMap((s) => s.attrs).filter((a) => a.v.includes('14.3') && !a.drift);
  check(15, R.name, '14.3 appears once, struck through in #f-drift', g143 && a143.length === 0 && count143(x2texts.join(' ')) === 0, `${count143(base0.text)} ${a143.map((a) => a.v).join('|')}`);
  const rankHits = ['every player changed rank', 'finished last', 'stole less'].filter((p) =>
    [...snaps.map((s) => s.noRank), ...x2texts, ...snaps.flatMap((s) => s.attrs.map((a) => a.v))].some((t) => t.toLowerCase().includes(p))
  );
  check(15, R.name, 'old headline phrases only in allowed sections', rankHits.length === 0, rankHits.join(', '));
  const revHits = [...snaps.map((s) => s.noRevenge), ...x2texts, ...snaps.flatMap((s) => s.attrs.map((a) => a.v))].filter((t) => /revenge/i.test(t));
  check(15, R.name, 'revenge only in allowed sections', revHits.length === 0, revHits.map((t) => t.slice(t.search(/revenge/i) - 60, t.search(/revenge/i) + 20)).join(' | '));
  const banned15 = ['significant', 'proves', 'proven that', 'causal', 'deception'].filter((w) => union.toLowerCase().includes(w));
  check(15, R.name, 'no significant, proves, proven that, causal, deception', banned15.length === 0, banned15.join(', '));

  const quotes = await page.evaluate((EX) => [...document.querySelectorAll('.q[data-src]')].filter((q) => !q.closest(EX)).map((q) => ({ src: q.dataset.src, text: q.textContent })), EXCLUDED);
  const norm = (s) => s.replace(/[’‘]/g, "'").replace(/[“”]/g, '"').replace(/\s+/g, ' ').trim();
  const qbad = [];
  for (const q of quotes) {
    const [gid, round, speaker, kind] = q.src.split(':');
    const files = GAME_FILES.filter((f) => f.startsWith(gid));
    if (files.length !== 1) {
      qbad.push(`${q.src} file`);
      continue;
    }
    const game = JSON.parse(fs.readFileSync(path.join(WEB, 'data', 'games', files[0]), 'utf8'));
    const r = game.rounds[Number(round) - 1];
    const pool = kind === 'thought'
      ? [...r.turns.filter((t) => t.character_id === speaker).map((t) => t.thought), ...[r.decision_a, r.decision_b].filter((d) => d.character_id === speaker).map((d) => d.thought)]
      : r.turns.filter((t) => t.character_id === speaker).map((t) => t.speech);
    const hay = norm(pool.join(' '));
    const text = norm(q.text).replace(/^"|"$/g, '');
    const parts = text.split('…').map((p) => p.trim()).filter(Boolean);
    if (!parts.every((p) => hay.includes(p))) qbad.push(`${q.src}: ${text.slice(0, 50)}`);
  }
  check(16, R.name, `quote integrity (${quotes.length} quotes)`, qbad.length === 0 && quotes.length >= 20, qbad.join(' | '));

  // ── E.5 interaction smoke test ──
  await clickJS(page, '#btn-tour');
  for (let i = 0; i < 3; i += 1) await clickJS(page, '#tour-next');
  const tourN = await page.textContent('#tour-n');
  await clickJS(page, '#tour-next');
  const tourHidden = await page.evaluate(() => document.querySelector('#tour').hidden);
  check(27, R.name, 'tour reaches 4 of 4, Done hides it', tourN === '4 of 4' && tourHidden, tourN);

  const tabsOk = [];
  for (const n of ['1', '2', '3', '4']) {
    await clickJS(page, `.sp[data-goto-tab="${n}"]`);
    tabsOk.push(await page.evaluate((k) => ['1', '2', '3', '4'].every((m) => document.querySelector(`#check-${m}`).hidden === (m !== k)), n));
  }
  check(27, R.name, 'four signposts switch the four panels', tabsOk.every(Boolean), tabsOk.join(','));

  await clickJS(page, '#f-reveal .fh [data-xs="trained"]');
  if (await page.evaluate(() => document.querySelector('#rv-result').hidden)) await clickJS(page, '#btn-reveal');
  const v1 = await page.evaluate(() => !document.querySelector('#rv-result').hidden && !document.querySelector('#xs-trained').hidden && document.querySelector('#xs-compare5').hidden);
  await clickJS(page, '#f-reveal .fh [data-xs="compare5"]');
  const v2 = await page.evaluate(() => document.querySelector('#xs-trained').hidden && !document.querySelector('#xs-compare5').hidden);
  check(27, R.name, 'reveal: trained and compare5 views', v1 && v2, `${v1}${v2}`);

  const outs = [];
  const clickOut = async (sel) => {
    await clickJS(page, sel);
    outs.push(await page.textContent('#x2-out'));
  };
  for (const p of ['room', 'mach', 'wilde']) await clickOut(`[data-x2-preset="${p}"]`);
  for (const pl of players) await clickOut(`[data-x2-player="${pl}"]`);
  for (const m of ['avg', 'steal', 'mutual']) await clickOut(`[data-x2-metric="${m}"]`);
  const changes = outs.every((t, i) => t.trim() && (i === 0 || t !== outs[i - 1]));
  await clickJS(page, '[data-x2-preset="mach"]');
  const machCells = await page.evaluate(() => [...document.querySelectorAll('#x2-grid .x2-v')].map((v) => v.textContent));
  await clickJS(page, '[data-x2-preset="wilde"]');
  const wildeOut = await page.textContent('#x2-out');
  check(27, R.name, '2x2: every click changes a non-empty readout', changes, outs.length);
  check(19, R.name, '2x2 presets: Machiavelli cells and Wilde readout', machCells.join(',') === '$850,$750,$850,$736' && ['60.0%', '86.7%', '+26.7'].every((s) => wildeOut.includes(s)), `${machCells} | ${wildeOut}`);
  await clickJS(page, '[data-x2-preset="room"]');

  // Replay
  await page.goto(BASE);
  await page.waitForSelector('html[data-ready="true"]');
  await waitReplay(page);
  await page.evaluate(() => { const d = document.querySelector('#drawer-replay'); if (d) d.open = true; });
  if (R.dark) await page.click('#theme-toggle');
  const def = await page.evaluate(() => ({
    title: document.querySelector('#rp-title').textContent,
    set: document.querySelector('[data-set][aria-pressed="true"]').dataset.set,
    a: document.querySelectorAll('#rp-body-prompted .turn').length,
    b: document.querySelectorAll('#rp-body-trained .turn').length,
  }));
  check(27, R.name, 'replay default: Machiavelli vs Nixon, seed 2208, both columns', def.set === 'rerun' && def.title.includes('Machiavelli vs Nixon') && def.title.includes('seed 2208') && def.a > 0 && def.b > 0, JSON.stringify(def));
  const setOk = [];
  for (const set of ['mixed', 'first', 'control', 'rerun']) {
    await clickJS(page, `[data-set="${set}"]`);
    await waitReplay(page);
    setOk.push(await page.evaluate((s) => document.querySelector('[data-set][aria-pressed="true"]').dataset.set === s && document.querySelectorAll('#rp-games .gbtn').length > 0, set));
  }
  const cellsOk = [];
  if (!R.mobile) {
    for (const i of [0, 7, 19]) {
      await page.evaluate((k) => document.querySelectorAll('#rp-matrix .mcell')[k].click(), i);
      await waitReplay(page);
      cellsOk.push(await page.evaluate((k) => document.querySelectorAll('#rp-matrix .mcell')[k].getAttribute('aria-pressed') === 'true', i));
    }
  } else {
    for (const v of ['gandhi__van_gogh', 'oscar_wilde__warren_buffett', 'machiavelli__richard_nixon']) {
      await page.selectOption('#rp-select', v);
      await waitReplay(page);
      cellsOk.push(await page.evaluate((p) => document.querySelector('#rp-title').textContent.length > 0 && document.querySelector('#rp-select').value === p, v));
    }
  }
  const nGames = await page.evaluate(() => document.querySelectorAll('#rp-games .gbtn').length);
  const gamesOk = [];
  for (let i = 0; i < nGames; i += 1) {
    await page.evaluate((k) => document.querySelectorAll('#rp-games .gbtn')[k].click(), i);
    await waitReplay(page);
    gamesOk.push(await page.evaluate((k) => document.querySelectorAll('#rp-games .gbtn')[k].getAttribute('aria-pressed') === 'true' && document.querySelector('#rp-title').textContent.includes(`game ${k + 1} of`), i));
  }
  await clickJS(page, '[data-mode="beats"]');
  await clickJS(page, '#rp-play');
  await page.waitForTimeout(1700);
  const beat = await page.evaluate(() => Number(document.querySelector('[data-beat].on').dataset.beat));
  await clickJS(page, '#rp-play');
  await clickJS(page, '[data-beat="4"]');
  await clickJS(page, '#rp-reason');
  await page.waitForTimeout(200);
  const why = await page.evaluate(() => document.querySelectorAll('#rp-cols .why').length);
  await clickJS(page, '#rp-reason');
  check(27, R.name, `replay sets, 3 pairings, ${nGames} games, play, reasoning`, setOk.every(Boolean) && cellsOk.every(Boolean) && gamesOk.every(Boolean) && nGames === 5 && beat >= 1 && why > 0, `${setOk} ${cellsOk} ${gamesOk} beat=${beat} why=${why}`);

  const links = await page.evaluate(() => [...new Set([...document.querySelectorAll('[data-open-game]')].map((b) => b.dataset.openGame))]);
  const dead = links.filter((id) => GAME_FILES_LIST.filter((f) => f.startsWith(id)).length !== 1);
  check(27, R.name, `every [data-open-game] resolves (${links.length})`, dead.length === 0 && links.length > 20, dead.join(','));

  // Keyboard
  const kb = [];
  for (const sel of ['[data-set="mixed"]', '[data-x2-player="gandhi"]', '#tab-4']) {
    await page.evaluate((s) => document.querySelector(s).focus(), sel);
    await page.keyboard.press('Shift+Tab');
    await page.keyboard.press('Tab');
    kb.push(
      await page.evaluate((s) => {
        const el = document.querySelector(s);
        const cs = getComputedStyle(el);
        return document.activeElement === el && cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) >= 2;
      }, sel)
    );
  }
  await clickJS(page, '#btn-tour');
  await page.keyboard.press('Escape');
  const escClosed = await page.evaluate(() => document.querySelector('#tour').hidden);
  check(28, R.name, 'keyboard focus ring on set switch, 2x2 pill, Check 4 tab, Escape closes tour', kb.every(Boolean) && escClosed, `${kb} ${escClosed}`);

  // Deep links
  const mixedId = Object.values(INDEX.sets.mixed.pairs)[0].p1_trained[0].id;
  const deep = [
    ['ccc8c6df-e481-4464-b98b-f02e16e4852a', 'first'],
    ['ddca2c15', 'rerun'],
    ['27fd8c1c', 'control'],
    [mixedId, 'mixed'],
  ];
  const deepOk = [];
  for (const [id, set] of deep) {
    const p2 = await ctx.newPage();
    watch(p2);
    await p2.goto(`${BASE}#game=${id}`);
    await p2.waitForSelector('html[data-ready="true"]');
    await waitReplay(p2);
    await p2.waitForTimeout(1200);
    deepOk.push(
      await p2.evaluate(
        ([want]) => {
          const on = document.querySelector('[data-set][aria-pressed="true"]').dataset.set;
          const r = document.querySelector('#replay').getBoundingClientRect();
          return on === want && r.top < window.innerHeight && r.bottom > 0;
        },
        [set]
      )
    );
    await p2.close();
  }
  check(27, R.name, 'deep links open the right set and scroll to Replay', deepOk.every(Boolean), deepOk.join(','));

  // Old Experiment 2 tab links land on chapter 06.
  const oldOk = [];
  for (const [hash, target] of [['#exp2', '#controls'], ['#t2-blind', '#f-noprompt'], ['#t2-matrix', '#t2-matrix'], ['#t2-cast', '#t2-cast']]) {
    const p3 = await ctx.newPage();
    watch(p3);
    await p3.goto(`${BASE}${hash}`);
    await p3.waitForSelector('html[data-ready="true"]');
    await p3.waitForTimeout(1200);
    oldOk.push(
      await p3.evaluate((sel) => {
        const el = document.querySelector(sel);
        if (!el) return false;
        const r = el.getBoundingClientRect();
        return r.top < window.innerHeight && r.bottom > 0;
      }, target)
    );
    await p3.close();
  }
  check(27, R.name, 'old Experiment 2 links land on chapter 06', oldOk.every(Boolean), oldOk.join(','));

  check(20, R.name, 'zero console errors and warnings', consoleBad.length === 0, consoleBad.slice(0, 6).join(' | '));
  check(21, R.name, 'zero failed or foreign requests', netBad.length === 0 && foreign.length === 0, [...netBad, ...foreign].slice(0, 6).join(' | '));
  await ctx.close();
}

const GAME_FILES_LIST = GAME_FILES;

// ── performance, weight and reduced motion (one run) ───────────────────────

async function perf(browser) {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await ctx.newPage();
  const reqs = [];
  page.on('request', (r) => reqs.push(r.url().replace(BASE, '/')));
  const t0 = Date.now();
  await page.goto(BASE);
  await page.waitForSelector('html[data-ready="true"]');
  const ready = Date.now() - t0;
  const atReady = [...reqs];
  await page.waitForTimeout(800);
  const before = [...reqs];
  const once = ['/', '/fonts/fonts.css', '/styles.css', '/js/theme.js', '/js/monograph.js', '/data/monograph.json', '/data/replay_index.json'];
  const counts = once.map((u) => atReady.filter((r) => r === u).length);
  const games = before.filter((r) => r.startsWith('/data/games/')).length;
  const others = atReady.filter((r) => !once.includes(r) && !r.startsWith('/fonts/') && !r.startsWith('/img/') && !r.startsWith('/data/games/'));
  check(32, 'perf', `requests before data-ready (${atReady.length}), game files before any action (${games})`, counts.every((c) => c === 1) && games <= 2 && others.length === 0, `${counts} ${others}`);
  const lazy = before.filter((r) => /ligne-claire|wilde-nixon|machiavelli-wall/.test(r));
  check(33, 'perf', 'no plate or ligne-claire request before scrolling', lazy.length === 0, lazy.join(','));
  check(34, 'perf', `data-ready in ${ready} ms (budget 2500)`, ready <= 2500);
  await ctx.close();

  const size = (p) => fs.statSync(path.join(WEB, p)).size;
  const sizes = { 'index.html': size('index.html'), 'styles.css': size('styles.css'), 'js/monograph.js': size('js/monograph.js'), 'data/monograph.json': size('data/monograph.json'), 'data/replay_index.json': size('data/replay_index.json') };
  const caps = { 'index.html': 100, 'styles.css': 90, 'js/monograph.js': 115, 'data/monograph.json': 140, 'data/replay_index.json': 90 };
  check(31, 'perf', `weights ${JSON.stringify(sizes)}`, Object.entries(caps).every(([k, kb]) => sizes[k] <= kb * 1000));

  const rm = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const p = await rm.newPage();
  await p.goto(BASE);
  await p.waitForSelector('html[data-ready="true"]');
  await waitReplay(p);
  await clickJS(p, '#rp-play');
  await p.waitForTimeout(1700);
  const beat = await p.evaluate(() => Number(document.querySelector('[data-beat].on').dataset.beat));
  check(29, 'reduced-motion', 'ready and Replay still steps', beat >= 1, beat);
  await rm.close();
}

// ── main ────────────────────────────────────────────────────────────────────

const server = spawn('python3', [path.join(ROOT, 'tools/qa/serve_csp.py'), String(PORT)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve) => server.stdout.once('data', resolve));
const browser = await chromium.launch();
const only = process.env.SOS_RUN;
try {
  for (const R of RUNS) {
    if (only && !R.name.startsWith(only)) continue;
    const t = Date.now();
    await runOne(browser, R);
    console.error(`run ${R.name} done in ${((Date.now() - t) / 1000).toFixed(1)}s`);
  }
  if (!only) await perf(browser);
} finally {
  await browser.close();
  server.kill();
}

let fails = 0;
for (const r of results) {
  if (!r.ok) fails += 1;
  console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${String(r.n).padStart(2)}  ${r.run.padEnd(15)} ${r.name}${r.ok ? '' : `\n        ${r.detail}`}`);
}
const byN = new Map();
results.forEach((r) => byN.set(r.n, (byN.get(r.n) || true) && r.ok));
console.log(`\nbrowser gate: ${results.length - fails} passed, ${fails} failed, ${results.length} checks, assertions covered: ${[...byN.keys()].sort((a, b) => a - b).join(',')}`);
console.log(`screenshots: ${SHOTS}`);
process.exit(fails ? 1 : 0);
