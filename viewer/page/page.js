(() => {
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const stage = $('stage'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const S = D.surfaces, T = D.tile, UM = D.um_per_px;
const calm = matchMedia('(prefers-reduced-motion: reduce)');

// Levels of grey, the same for both pictures: FLOOR is blank papyrus, TOP is certain ink.
const FLOOR = 32, TOP = 240;
const PAPER = [231, 221, 199], INK = [27, 21, 17];
const MODES = ['divider', 'side', 'one'], MAXZ = 4;

let s = null;                       // surface shown
const v = { x: 0, y: 0, z: .1 };    // centre in picture pixels; z = screen pixels per picture pixel
let mode = innerWidth >= 900 ? 'side' : 'divider', div = .5, light = false, gain = 1, held = null, mark = null;
let W = 0, H = 0, dpr = 1, dirty = true, motion = null, hover = null, place = -1;

// ---------- text ----------
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
$('title').textContent = D.title;
for (const k of ['what', 'measured', 'caveat']) $(k).textContent = D[k] || '';
{
  const p = $('licence'); p.append(D.licence + ' ');
  (D.links || []).forEach((l, i) => { const a = el('a', l.text); a.href = l.url; p.append(i ? ', ' : '', a); });
  // wide screens: both text blocks live in one scrolling column; narrow: they flow around the viewer
  const side = el('div', null, 'side'), app = $('app'), intro = app.querySelector('.intro'), notes = app.querySelector('.notes');
  const narrow = matchMedia('(max-width:1000px)');
  const more = $('more'), bar = more.parentNode, caveat = $('caveat');
  const arrange = () => {
    if (narrow.matches) { app.prepend(intro); $('strip').after(more); app.append(notes); notes.prepend(caveat); side.remove(); }
    else { intro.append(caveat); bar.append(more); side.append(intro, notes); app.prepend(side); }
  };
  narrow.addEventListener('change', arrange); arrange();
}
const nameOf = { b: D.before_name, a: D.after_name };
function tag(e, k) { e.replaceChildren(el('b', k === 'b' ? 'Before' : 'After'), ' ', el('span', nameOf[k])); }

// ---------- tiles ----------
// Tiles are plain images, so the page also works from file://. Both pictures use one
// grid and one rounding rule: a pixel of one always lands exactly on the same pixel of the other.
const cache = new Map(); let loading = 0, queue = [], failed = 0;
const url = (k, l, r, c) => `tiles/${s.id}/${k}/${l}/${r}_${c}.${D.ext}`;
const has = (l, r, c) => { const q = s.levels[l]; return s.have[l][r * q.nc + c] === '1'; };
function get(k, l, r, c) { const t = cache.get(url(k, l, r, c)); if (t) t.used = performance.now(); return t && t.ok ? t.img : null; }
function pump() {
  while (loading < 10 && queue.length) {
    const u = queue.shift(); if (cache.has(u)) continue;
    const t = { img: new Image(), ok: false, used: performance.now() }; cache.set(u, t); loading++;
    t.img.decoding = 'async'; t.img.src = u;
    t.img.decode().then(() => { t.ok = true; dirty = true; }, () => { if (!failed++) say('Some picture tiles could not be loaded.'); })
      .finally(() => { loading--; pump(); });
  }
  if (cache.size > 420 && !queue.length) {
    const old = [...cache].filter(([, t]) => t.ok).sort((a, b) => a[1].used - b[1].used);
    for (const [u] of old.slice(0, cache.size - 320)) cache.delete(u);
  }
}
function levelFor(z) { let l = 0; while (l + 1 < s.levels.length && s.levels[l + 1].w / s.w >= z * dpr * .8) l++; return l; }

// ---------- geometry ----------
const stacked = () => W < 700 && H > W * .8;
function panes() {
  if (mode !== 'side' || held) return [{ x: 0, y: 0, w: W, h: H, k: null }];
  if (stacked()) { const h = Math.floor((H - 4) / 2); return [{ x: 0, y: 0, w: W, h, k: 'b' }, { x: 0, y: H - h, w: W, h, k: 'a' }]; }
  const w = Math.floor((W - 4) / 2); return [{ x: 0, y: 0, w, h: H, k: 'b' }, { x: W - w, y: 0, w, h: H, k: 'a' }];
}
const paneAt = (x, y) => { const p = panes(); return p.find(q => x >= q.x && x < q.x + q.w && y >= q.y && y < q.y + q.h) || p[0]; };
const toPic = (p, x, y) => [v.x + (x - p.x - p.w / 2) / v.z, v.y + (y - p.y - p.h / 2) / v.z];
const toScr = (p, x, y) => [p.x + p.w / 2 + (x - v.x) * v.z, p.y + p.h / 2 + (y - v.y) * v.z];
const fitZ = () => { const p = panes()[0]; return Math.min(p.w * .97 / s.w, p.h * .94 / s.h); };
function clamp() {
  v.z = Math.min(MAXZ, Math.max(fitZ() * .7, v.z));
  v.x = Math.min(s.w, Math.max(0, v.x)); v.y = Math.min(s.h, Math.max(0, v.y));
}

// ---------- drawing ----------
function drawPicture(k, p, want) {
  const l = levelFor(v.z), q = s.levels[l], ax = s.w / q.w, ay = s.h / q.h;
  const ox = (p.x + p.w / 2) * dpr, oy = (p.y + p.h / 2) * dpr, z = v.z * dpr;
  const X = x => Math.round(ox + (x - v.x) * z), Y = y => Math.round(oy + (y - v.y) * z);
  const [px0, py0] = toPic(p, p.x, p.y), [px1, py1] = toPic(p, p.x + p.w, p.y + p.h);
  const c0 = Math.max(0, Math.floor(px0 / ax / T)), c1 = Math.min(q.nc - 1, Math.floor(px1 / ax / T));
  const r0 = Math.max(0, Math.floor(py0 / ay / T)), r1 = Math.min(q.nr - 1, Math.floor(py1 / ay / T));
  const cx = (c0 + c1) / 2, cy = (r0 + r1) / 2;
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
    if (!has(l, r, c)) continue;
    const a0 = c * T * ax, b0 = r * T * ay, a1 = Math.min(q.w, (c + 1) * T) * ax, b1 = Math.min(q.h, (r + 1) * T) * ay;
    const x = X(a0), y = Y(b0), w = X(a1) - x, h = Y(b1) - y;
    const im = get(k, l, r, c);
    if (im) { ctx.drawImage(im, x, y, w, h); continue; }
    want.push([Math.hypot(c - cx, r - cy), url(k, l, r, c)]);
    for (let m = l + 1; m < s.levels.length; m++) {      // a coarser tile until the sharp one arrives
      const f = 2 ** (m - l), g = get(k, m, Math.floor(r / f), Math.floor(c / f)); if (!g) continue;
      const Q = s.levels[m], bx = Q.w / s.w, by = Q.h / s.h, sx = a0 * bx - Math.floor(c / f) * T, sy = b0 * by - Math.floor(r / f) * T;
      ctx.drawImage(g, sx, sy, Math.max(.01, Math.min(g.naturalWidth - sx, (a1 - a0) * bx)), Math.max(.01, Math.min(g.naturalHeight - sy, (b1 - b0) * by)), x, y, w, h); break;
    }
    if (l) {                                             // and any finer ones already here
      const F = s.levels[l - 1], fx = s.w / F.w, fy = s.h / F.h;
      for (let i = 0; i < 4; i++) {
        const R = 2 * r + (i >> 1), C = 2 * c + (i & 1); if (R >= F.nr || C >= F.nc) continue;
        const g = get(k, l - 1, R, C); if (!g) continue;
        const u = X(C * T * fx), w0 = Y(R * T * fy); ctx.drawImage(g, u, w0, X(Math.min(F.w, (C + 1) * T) * fx) - u, Y(Math.min(F.h, (R + 1) * T) * fy) - w0);
      }
    }
  }
}
const rgb = a => `rgb(${a.map(Math.round).join()})`, grey = g => rgb([g, g, g]);
function drawPane(p, want) {
  const z = v.z * dpr, ox = (p.x + p.w / 2) * dpr, oy = (p.y + p.h / 2) * dpr;
  const L = Math.max(Math.round(p.x * dpr), Math.round(ox - v.x * z)), U = Math.max(Math.round(p.y * dpr), Math.round(oy - v.y * z));
  const R = Math.min(Math.round((p.x + p.w) * dpr), Math.round(ox + (s.w - v.x) * z)), B = Math.min(Math.round((p.y + p.h) * dpr), Math.round(oy + (s.h - v.y) * z));
  if (R <= L || B <= U) return;
  const over = (op, colour) => { ctx.globalCompositeOperation = op; ctx.fillStyle = colour; ctx.fillRect(L, U, R - L, B - U); };
  ctx.save(); ctx.beginPath(); ctx.rect(L, U, R - L, B - U); ctx.clip();
  over('source-over', grey(FLOOR));
  const single = held || p.k || (mode === 'one' ? 'a' : null);
  if (single) {
    drawPicture(single, p, want);
    if (!p.k) { ctx.save(); ctx.beginPath(); ctx.rect(0, 0, 0, 0); ctx.clip(); drawPicture(single === 'a' ? 'b' : 'a', p, want); ctx.restore(); } // fetch the other so a flip is instant
  } else {
    const dx = Math.round(div * W * dpr);
    for (const [k, a, b] of [['b', 0, dx], ['a', dx, W * dpr]]) { ctx.save(); ctx.beginPath(); ctx.rect(a, 0, b - a, H * dpr); ctx.clip(); drawPicture(k, p, want); ctx.restore(); }
  }
  over('lighten', grey(FLOOR)); over('difference', grey(FLOOR));                 // blank papyrus becomes 0
  over('color-dodge', grey(255 * (1 - (TOP - FLOOR) / 255 / gain)));             // certain ink becomes 1
  if (!light) { over('difference', '#fff'); over('multiply', rgb(PAPER.map((q, i) => q - INK[i]))); over('lighter', rgb(INK)); }
  const m = s.maskImg;
  if (m && m.ok) {                                                               // cut away what is not papyrus
    const [x0, y0] = toPic(p, L / dpr, U / dpr), fx = m.naturalWidth / s.w, fy = m.naturalHeight / s.h;
    ctx.globalCompositeOperation = 'destination-out';
    const sx = Math.max(0, x0 * fx), sy = Math.max(0, y0 * fy);
    ctx.drawImage(m, sx, sy, Math.min(m.naturalWidth - sx, (R - L) / z * fx), Math.min(m.naturalHeight - sy, (B - U) / z * fy), L, U, R - L, B - U);
  }
  ctx.restore();
}
function draw() {
  ctx.globalCompositeOperation = 'source-over'; ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'medium';
  const want = [], P = panes(); for (const p of P) drawPane(p, want);
  const seen = new Set(); queue = want.sort((a, b) => a[0] - b[0]).map(w => w[1]).filter(u => !cache.has(u) && !seen.has(u) && seen.add(u));
  for (const k of 'ab') { const l = s.levels.length - 1, u = url(k, l, 0, 0); if (has(l, 0, 0) && !cache.has(u)) queue.unshift(u); }
  pump(); overlay(P);
}
function overlay(P) {
  const two = P.length > 1, one = held || (mode === 'one' ? 'a' : null);
  $('divider').hidden = two || !!one; $('divider').style.left = div * W + 'px'; $('divider').setAttribute('aria-valuenow', Math.round(div * 100));
  $('split').hidden = !two;
  const tl = $('tagL'), tr = $('tagR'); tl.className = 'tag left'; tr.className = 'tag right'; tr.style.top = '';
  if (one) { tag(one === 'b' ? tl : tr, one); tl.hidden = one !== 'b'; tr.hidden = one !== 'a'; }
  else {
    tag(tl, 'b'); tag(tr, 'a'); tl.hidden = tr.hidden = false;
    if (two) {
      const st = $('split').style, b = P[1], a = P[0];
      if (b.y) { Object.assign(st, { left: 0, width: '100%', top: a.h + 'px', height: b.y - a.h + 'px' }); tr.style.top = b.y + 'px'; tr.className = 'tag left'; }
      else { Object.assign(st, { top: 0, height: '100%', left: a.w + 'px', width: b.x - a.w + 'px' }); }
    } else { tl.hidden = div * W < tl.offsetWidth * .8; tr.hidden = (1 - div) * W < tr.offsetWidth * .8; }
  }
  // scale bar
  const mm = UM / 1000, max = Math.min(180, W * .3) / v.z * mm; let n = 10 ** Math.floor(Math.log10(max)); n = [5, 2, 1].map(q => q * n).find(q => q <= max);
  $('scale').firstChild.style.width = n / mm * v.z + 'px'; $('scale').lastChild.textContent = n >= 1 ? `${n} mm` : `${+(n).toPrecision(1)} mm`;
  // cursor, ghost cursor, mark
  const g = $('ghost'); g.hidden = true; let txt = '';
  if (hover) {
    const p = paneAt(hover.x, hover.y), [x, y] = toPic(p, hover.x, hover.y);
    if (x >= 0 && y >= 0 && x < s.w && y < s.h) {
      txt = `x ${Math.floor(x)}  y ${Math.floor(y)}`;
      if (two) { const o = P[p === P[0] ? 1 : 0], [a, b] = toScr(o, x, y); g.hidden = false; g.style.left = a + 'px'; g.style.top = b + 'px'; }
    }
  }
  if (!txt) txt = `centre x ${Math.round(v.x)}  y ${Math.round(v.y)}`;
  $('pos').textContent = txt;
  const m = $('mark'); m.hidden = !mark;
  if (mark) { const [a, b] = toScr(P[P.length - 1], ...mark); m.hidden = b < P[P.length - 1].y || a < P[P.length - 1].x; m.style.left = a + 'px'; m.style.top = b + 'px'; }
  // the visible part, on the thumbnail
  const i = s.box, p = P[0], q = t => Math.max(0, Math.min(100, t)) + '%', w = p.w / v.z, h = p.h / v.z;
  i.style.left = q((v.x - w / 2) / s.w * 100); i.style.top = q((v.y - h / 2) / s.h * 100);
  i.style.right = q(100 - (v.x + w / 2) / s.w * 100); i.style.bottom = q(100 - (v.y + h / 2) / s.h * 100);
}

// ---------- motion ----------
let last = 0;
function frame(t) {
  const dt = Math.min(50, t - last || 16); last = t;
  if (motion && motion.step(dt)) motion = null, dirty = true;
  if (motion) dirty = true;
  if (dirty && W) { dirty = false; clamp(); draw(); if (!motion) saveSoon(); }
  requestAnimationFrame(frame);
}
function zoomAt(f, x = W / 2, y = H / 2) {
  const p = paneAt(x, y); if (x === W / 2 && panes().length > 1) { x = p.x + p.w / 2; y = p.y + p.h / 2; }
  const [ax, ay] = toPic(p, x, y), base = motion && motion.goal || v.z;
  const goal = Math.min(MAXZ, Math.max(fitZ() * .7, base * f));
  motion = { goal, step(dt) {
    const e = calm.matches ? 1 : 1 - Math.exp(-dt / 55), done = Math.abs(Math.log(goal / v.z)) < .004 || e === 1;
    v.z = done ? goal : v.z * (goal / v.z) ** e;
    v.x = ax - (x - p.x - p.w / 2) / v.z; v.y = ay - (y - p.y - p.h / 2) / v.z; return done;
  } };
}
function flyTo(x, y, z) {
  const a = { ...v }; let t = 0;
  if (calm.matches) { Object.assign(v, { x, y, z }); motion = null; dirty = true; return; }
  // zoom out a little on long moves so the eye can follow
  const far = Math.min(1.2, Math.hypot(x - a.x, y - a.y) * Math.min(a.z, z) / Math.max(W, 1) / 2.5);
  motion = { step(dt) {
    t = Math.min(1, t + dt / 650); const e = t < .5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2;
    v.x = a.x + (x - a.x) * e; v.y = a.y + (y - a.y) * e; v.z = a.z * (z / a.z) ** e * Math.exp(-far * Math.sin(Math.PI * e)); return t === 1;
  } };
}
function glide(vx, vy) {
  if (calm.matches || Math.hypot(vx, vy) < .15) return;
  motion = { step(dt) { v.x -= vx * dt / v.z; v.y -= vy * dt / v.z; const k = Math.exp(-dt / 160); vx *= k; vy *= k; return Math.hypot(vx, vy) < .02; } };
}

// ---------- surfaces and places ----------
const strip = $('strip');
S.forEach((q, i) => {
  const b = el('button'), im = el('span', null, 'im'), pic = el('img'); b.type = 'button';
  pic.src = `tiles/${q.id}/thumb.png`; pic.alt = ''; pic.loading = 'lazy'; im.style.width = Math.max(44, Math.round(58 * q.w / q.h)) + 'px'; pic.draggable = false;
  q.box = el('i'); q.box.hidden = true; im.append(pic, q.box); b.append(im, el('span', q.short, 't')); b.title = q.title;
  b.onclick = e => {
    if (s === q && e.detail) { const r = im.getBoundingClientRect(); flyTo((e.clientX - r.left) / r.width * q.w, (e.clientY - r.top) / r.height * q.h, v.z); return; }
    choosePlace(-1); show(q); home();
  };
  q.btn = b; strip.append(b);
});
function show(q) {
  if (s === q) return;
  if (s) { s.btn.removeAttribute('aria-current'); s.box.hidden = true; }
  s = q; mark = null; motion = null; queue = []; dirty = true;
  q.btn.setAttribute('aria-current', 'true'); q.box.hidden = false;
  const r = q.btn.offsetLeft - strip.offsetLeft; strip.scrollTo({ left: r - (strip.clientWidth - q.btn.offsetWidth) / 2, behavior: calm.matches ? 'auto' : 'smooth' });
  if (!q.maskImg) { const m = q.maskImg = new Image(); m.src = `tiles/${q.id}/mask.png`; m.decode().then(() => { m.ok = true; dirty = true; }, () => {}); }
  $('sTitle').textContent = q.title; $('sNote').textContent = q.note || '';
  const dl = $('sNumbers'); dl.replaceChildren();
  const row = (a, b) => dl.append(el('dt', a), el('dd', b));
  if (q.title !== q.id) row('Surface', q.id);
  row('Picture', `${q.w} × ${q.h} px`); row('Papyrus', `${(q.w * UM / 1e4).toFixed(1)} × ${(q.h * UM / 1e4).toFixed(1)} cm`);
  for (const [a, b] of q.numbers || []) row(a, b);
  const f = $('sFiles'); f.replaceChildren();
  if (q.before_url || q.after_url) f.append('Full pictures: ');
  for (const [u, t] of [[q.before_url, 'before'], [q.after_url, 'after']]) if (u) { const a = el('a', t); a.href = u; a.setAttribute('download', ''); f.append(a); }
}
function home(fly) {
  const z = fitZ(); if (fly) flyTo(s.w / 2, s.h / 2, z); else { Object.assign(v, { x: s.w / 2, y: s.h / 2, z }); motion = null; dirty = true; }
}
const places = (D.places || []).map(p => ({ ...p, q: S.find(q => q.id === p.surface) })).filter(p => p.q);
$('placesBox').hidden = !places.length;
places.forEach((p, i) => {
  const li = el('li'), b = el('button', p.caption); b.type = 'button'; b.append(el('small', p.q.title));
  b.onclick = () => { goPlace(i); const t = $('stage').getBoundingClientRect(); if (t.top < 0 || t.top > innerHeight / 2) $('stage').scrollIntoView({ block: 'start', behavior: calm.matches ? 'auto' : 'smooth' }); }; p.btn = b; li.append(b); $('places').append(li);
});
function choosePlace(i) { if (places[place]) places[place].btn.removeAttribute('aria-current'); place = i; if (places[i]) places[i].btn.setAttribute('aria-current', 'true'); }
function goPlace(i, jump) {
  const p = places[i]; choosePlace(i);
  const z = p.zoom * Math.min(1, Math.max(.4, panes()[0].w / 900));   // same piece of papyrus on a small screen
  if (s !== p.q) { show(p.q); jump = true; }
  if (jump) { Object.assign(v, { x: p.x, y: p.y, z }); motion = null; dirty = true; } else flyTo(p.x, p.y, z);
}
function step(d) { const i = S.indexOf(s) + d; if (S[i]) { choosePlace(-1); show(S[i]); home(); } }

// ---------- link ----------
function link() {
  let h = `#s=${encodeURIComponent(s.id)}&x=${Math.round(v.x)}&y=${Math.round(v.y)}&z=${+v.z.toPrecision(4)}&m=${mode}`;
  if (mode === 'divider' && Math.abs(div - .5) > .004) h += `&d=${div.toFixed(3)}`;
  if (light) h += '&light=1'; if (gain !== 1) h += `&g=${gain}`; if (mark) h += `&p=${mark.map(Math.round).join()}`;
  return h;
}
let timer = 0, mine = '';
function saveSoon() {
  clearTimeout(timer); timer = setTimeout(() => { mine = link(); if (mine !== location.hash) try { history.replaceState(null, '', mine); } catch (e) { /* the copy button still works */ } }, 300);
}
function load() {
  const h = new URLSearchParams(location.hash.slice(1)), q = S.find(k => k.id === h.get('s')); if (!q) return false;
  const n = (k, d) => { const t = parseFloat(h.get(k)); return Number.isFinite(t) ? t : d; };
  show(q); choosePlace(-1);
  if (MODES.includes(h.get('m'))) mode = h.get('m');
  div = Math.min(1, Math.max(0, n('d', .5))); light = h.get('light') === '1'; gain = Math.min(4, Math.max(1, n('g', 1)));
  const p = (h.get('p') || '').split(',').map(Number); mark = p.length === 2 && p.every(Number.isFinite) ? p : null;
  controls(); v.x = n('x', q.w / 2); v.y = n('y', q.h / 2); v.z = n('z', fitZ()); motion = null; dirty = true; return true;
}
addEventListener('hashchange', () => { if (location.hash !== mine) load(); });
let sayT = 0; function say(t) { $('msg').textContent = t; clearTimeout(sayT); sayT = setTimeout(() => $('msg').textContent = '', 2600); }
async function copy() {
  const u = location.href.split('#')[0] + link(); let ok = false;
  try { await navigator.clipboard.writeText(u); ok = true; } catch (e) {
    const a = el('textarea', u); a.style.cssText = 'position:fixed;opacity:0'; document.body.append(a); a.select(); try { ok = document.execCommand('copy'); } catch (e2) {} a.remove();
  }
  if (ok) say('Link copied'); else { history.replaceState(null, '', link()); say('Copy the link from the address bar'); }
}

// ---------- controls ----------
function controls() {
  document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === mode));
  $('light').checked = light; $('gain').value = gain; document.body.classList.toggle('light', light);
  $('hold').hidden = mode !== 'one'; $('hold').textContent = held === 'b' ? 'Showing before' : 'Hold to see before'; dirty = true;
}
function setMode(m) { mode = m; controls(); }
function hold(k) { if (held !== k) { held = k; controls(); } }
document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => setMode(b.dataset.mode));
$('zin').onclick = () => zoomAt(1.6); $('zout').onclick = () => zoomAt(1 / 1.6); $('fit').onclick = () => home(true);
$('light').onchange = e => { light = e.target.checked; controls(); };
$('gain').oninput = e => { gain = +e.target.value; dirty = true; };
$('copy').onclick = copy;
{
  const b = $('hold'); b.onpointerdown = e => { b.setPointerCapture(e.pointerId); hold('b'); e.stopPropagation(); };
  b.onpointerup = b.onpointercancel = b.onlostpointercapture = () => hold(null); b.oncontextmenu = e => e.preventDefault();
  b.onkeydown = e => { if (e.key === ' ' || e.key === 'Enter') { hold('b'); e.preventDefault(); e.stopPropagation(); } }; b.onkeyup = () => hold(null);
}
addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input[type=range]')) return;
  const onDivider = e.target === $('divider'), px = (e.shiftKey ? 400 : 90) / v.z, k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const pan = (x, y) => { motion = null; v.x += x; v.y += y; dirty = true; }, d = t => { div = Math.min(1, Math.max(0, div + t)); dirty = true; };
  const act = {
    ArrowLeft: () => onDivider ? d(-.02) : pan(-px, 0), ArrowRight: () => onDivider ? d(.02) : pan(px, 0), ArrowUp: () => pan(0, -px), ArrowDown: () => pan(0, px),
    '+': () => zoomAt(1.4), '=': () => zoomAt(1.4), '-': () => zoomAt(1 / 1.4), '0': () => home(true), a: () => hold('a'), b: () => hold('b'),
    '1': () => setMode('divider'), '2': () => setMode('side'), '3': () => setMode('one'), ',': () => d(-.02), '.': () => d(.02),
    n: () => places.length && goPlace((place + 1) % places.length), p: () => places.length && goPlace((Math.max(place, 0) + places.length - 1) % places.length),
    '[': () => step(-1), ']': () => step(1), i: () => { light = !light; controls(); }, c: copy, Escape: () => { mark = null; dirty = true; },
  }[k];
  if (!act || (k.startsWith('Arrow') && e.target.closest('.side,.notes'))) return;
  if (e.repeat && 'npic123'.includes(k)) return; act(); e.preventDefault();
});
addEventListener('keyup', e => { const k = e.key.toLowerCase(); if ((k === 'a' || k === 'b') && held === k) hold(null); });
addEventListener('blur', () => hold(null));

// ---------- pointer ----------
const pts = new Map(); let trail = [], pinch = null, downAt = null, tap = 0;
const at = e => { const r = stage.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
stage.addEventListener('pointerdown', e => {
  if (e.button || e.target.closest('#hold,#divider')) return;
  const p = at(e); stage.setPointerCapture(e.pointerId); pts.set(e.pointerId, p); motion = null; trail = [{ ...p, t: e.timeStamp }]; downAt = p; stage.classList.add('drag');
  if (pts.size === 2) { const [a, b] = [...pts.values()]; const m = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, q = paneAt(m.x, m.y); pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), z: v.z, q, pic: toPic(q, m.x, m.y) }; }
});
stage.addEventListener('pointermove', e => {
  const p = at(e); hover = e.pointerType === 'touch' ? null : p; dirty = true;
  const o = pts.get(e.pointerId); if (!o) return;
  pts.set(e.pointerId, p);
  if (pinch && pts.size >= 2) {
    const [a, b] = [...pts.values()], q = pinch.q, x = (a.x + b.x) / 2, y = (a.y + b.y) / 2;
    v.z = Math.min(MAXZ, Math.max(fitZ() * .7, pinch.z * Math.hypot(a.x - b.x, a.y - b.y) / Math.max(20, pinch.d)));
    v.x = pinch.pic[0] - (x - q.x - q.w / 2) / v.z; v.y = pinch.pic[1] - (y - q.y - q.h / 2) / v.z; trail = []; downAt = null;
  } else {
    v.x -= (p.x - o.x) / v.z; v.y -= (p.y - o.y) / v.z; trail.push({ ...p, t: e.timeStamp }); trail = trail.filter(q => e.timeStamp - q.t < 90);
    if (downAt && Math.hypot(p.x - downAt.x, p.y - downAt.y) > 6) downAt = null;
  }
});
function up(e) {
  if (!pts.delete(e.pointerId)) return; pinch = null; if (pts.size) { trail = []; return; }
  stage.classList.remove('drag');
  if (downAt && e.type === 'pointerup') {
    const p = at(e);
    if (e.shiftKey) { mark = toPic(paneAt(p.x, p.y), p.x, p.y); dirty = true; tap = 0; }
    else if (tap && e.timeStamp - tap < 320) { zoomAt(2, p.x, p.y); tap = 0; } else tap = e.timeStamp;
  } else if (trail.length > 1 && e.timeStamp - trail[trail.length - 1].t < 50) { /* let go while moving */ const a = trail[0], b = trail[trail.length - 1], t = Math.max(1, e.timeStamp - a.t); glide((b.x - a.x) / t, (b.y - a.y) / t); }
}
stage.addEventListener('pointerup', up); stage.addEventListener('pointercancel', up);
stage.addEventListener('touchmove', e => e.preventDefault(), { passive: false });   // or the browser may take it for a fling and swallow the next tap
stage.addEventListener('pointerleave', () => { hover = null; dirty = true; });
stage.addEventListener('wheel', e => {
  e.preventDefault(); const u = e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? 300 : 1, p = at(e);
  if (!e.ctrlKey && (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY))) { motion = null; v.x += (e.deltaX || e.deltaY) * u / v.z; dirty = true; return; }
  zoomAt(Math.exp(-Math.max(-240, Math.min(240, e.deltaY * u)) * (e.ctrlKey ? .01 : .0022)), p.x, p.y);
}, { passive: false });
{
  const d = $('divider'); let on = null;
  d.addEventListener('pointerdown', e => { if (e.button) return; d.setPointerCapture(e.pointerId); on = at(e).x - div * W; e.stopPropagation(); });
  d.addEventListener('pointermove', e => { if (on === null) return; div = Math.min(1, Math.max(0, (at(e).x - on) / W)); dirty = true; });
  d.addEventListener('pointerup', () => on = null); d.addEventListener('pointercancel', () => on = null);
}

// ---------- start ----------
function size() {
  const r = stage.getBoundingClientRect(); dpr = Math.min(3, window.devicePixelRatio || 1); W = Math.round(r.width); H = Math.round(r.height);
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); dirty = true;
  if (canvas.width && s) { dirty = false; clamp(); draw(); }
}
size(); new ResizeObserver(size).observe(stage);
if (!load()) { if (places.length) goPlace(Math.min(D.start || 0, places.length - 1), true); else { show(S[0]); home(); } }
controls(); requestAnimationFrame(frame);
window.viewer = { get state() { return { surface: s.id, ...v, mode, div, held, light, gain, mark, still: !motion && !dirty && !loading && !queue.length, failed }; } };
})();
