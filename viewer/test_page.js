#!/usr/bin/env node
/* Checks a built site in a real browser:
     node test_page.js SITE BEFORE_DIR AFTER_DIR [SCREENSHOT_DIR]
   Needs Playwright with Chromium. BEFORE_DIR and AFTER_DIR hold the pictures the site was built from;
   the registration check compares what is on the screen with those files. Code: MIT. */
const { chromium } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const [, , site, beforeDir, afterDir, shots] = process.argv;
if (!afterDir) { console.error('node test_page.js SITE BEFORE_DIR AFTER_DIR [SCREENSHOT_DIR]'); process.exit(2); }
const roots = { site, before: beforeDir, after: afterDir };
const TYPE = { html: 'text/html', js: 'text/javascript', json: 'application/json', png: 'image/png', jpg: 'image/jpeg', webp: 'image/webp' };
let bad = 0; const check = (ok, text, more = '') => { console.log((ok ? 'ok    ' : 'FAIL  ') + text + (more ? '  ' + more : '')); if (!ok) bad++; };
const near = (a, b, t) => Math.abs(a - b) <= t;

(async () => {
  const server = http.createServer((q, a) => {
    const [root, ...rest] = decodeURIComponent(new URL(q.url, 'http://x').pathname).slice(1).split('/');
    const f = roots[root] && path.join(roots[root], rest.join('/') || 'index.html');
    if (!f || !fs.existsSync(f)) { a.writeHead(404); a.end(); return; }
    a.writeHead(200, { 'content-type': TYPE[f.split('.').pop()] || 'application/octet-stream' }); fs.createReadStream(f).pipe(a);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const web = `http://127.0.0.1:${server.address().port}/`, disk = 'file://' + path.resolve(site) + '/index.html';
  const browser = await chromium.launch(), problems = [];
  const open = async (url, o = {}) => {
    const c = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...o }), p = await c.newPage();
    // the readback hint is caused by this test, not by the page
    p.on('console', m => { if (m.type() !== 'log' && !/willReadFrequently/.test(m.text())) problems.push(m.text()); }); p.on('pageerror', e => problems.push(e.message));
    p.on('requestfailed', r => { if (!/ERR_ABORTED/.test(r.failure().errorText)) problems.push(r.url()); });
    p.on('request', r => { const u = r.url(); if (!u.startsWith(web) && !u.startsWith('file:') && !u.startsWith('data:')) problems.push('external request ' + u); });
    await p.goto(url); await still(p); return p;
  };
  const still = async p => { await p.waitForTimeout(60); await p.waitForFunction(() => viewer.state.still, null, { timeout: 60000 }); };
  const st = p => p.evaluate(() => viewer.state);
  const shot = async (p, n) => { if (shots) { fs.mkdirSync(shots, { recursive: true }); await p.screenshot({ path: path.join(shots, n + '.png') }); } };
  // colours of single screen points, read from the canvas
  const strip = (p, x) => p.evaluate(x => { const c = canvas, d = devicePixelRatio; return [...c.getContext('2d').getImageData(Math.round(x * d), 0, 1, c.height).data].join(); }, x);

  // ---- over http
  let p = await open(web + 'site/'); await shot(p, '1-opening');
  const ids = await p.evaluate(() => JSON.parse(data.textContent).surfaces.map(s => s.id));
  check((await st(p)).failed === 0, 'opens over http, all tiles load');
  const box = await p.locator('#stage').boundingBox(), cx = box.x + box.width / 2, cy = box.y + box.height / 2;

  await p.click('[data-mode=divider]'); await still(p);
  const A = await st(p);
  await p.mouse.move(cx, cy + 90); await p.mouse.down(); await p.mouse.move(cx - 250, cy + 90, { steps: 6 }); await p.mouse.up(); await still(p);
  check(near((await st(p)).div, .5 - 250 / box.width, .004), 'divider follows the pointer');
  check((await st(p)).x === A.x, 'moving the divider does not move the picture');
  const mid = await strip(p, box.width * .45), left = await strip(p, box.width * .1);
  await p.keyboard.down('b'); await still(p); const midB = await strip(p, box.width * .45), leftB = await strip(p, box.width * .1); await shot(p, '2-hold-before');
  check(mid !== midB && left === leftB, 'holding B turns the after side into before, and changes nothing on the before side');
  await p.keyboard.up('b'); await still(p); check(await strip(p, box.width * .45) === mid, 'letting go brings the after side back');
  await p.keyboard.down('a'); await still(p); check(await strip(p, box.width * .45) === mid && await strip(p, box.width * .1) !== left, 'holding A does the opposite'); await p.keyboard.up('a');

  await p.mouse.move(cx + 200, cy - 100); const w0 = await st(p); await p.mouse.wheel(0, -300); await p.waitForTimeout(500); await still(p); const w1 = await st(p);
  check(w1.z > w0.z * 1.2 && near(w0.x + 200 / w0.z, w1.x + 200 / w1.z, 1.5) && near(w0.y - 100 / w0.z, w1.y - 100 / w1.z, 1.5), 'wheel zooms and keeps the point under the pointer in place');
  await p.mouse.down(); await p.mouse.move(cx + 100, cy - 40, { steps: 5 }); await p.waitForTimeout(150); await p.mouse.up(); await still(p); const w2 = await st(p);
  check(near(w2.x - w1.x, 100 / w1.z, 2) && near(w2.y - w1.y, -60 / w1.z, 2), 'drag moves the picture');

  await p.click('[data-mode=side]'); await p.mouse.move(box.x + 300, cy); await still(p); await shot(p, '3-side-by-side');
  check((await st(p)).mode === 'side' && await p.locator('#ghost').isVisible() && !await p.locator('#divider').isVisible(), 'side by side, with the pointer shown in both pictures');
  await p.click('[data-mode=one]'); await still(p); const one = await strip(p, 200); const hb = await p.locator('#hold').boundingBox();
  await p.mouse.move(hb.x + 20, hb.y + 10); await p.mouse.down(); await still(p); check(one !== await strip(p, 200), 'one at a time: the button shows the before picture while held'); await p.mouse.up();
  await still(p); check(one === await strip(p, 200), 'and the after picture again on release');

  const t = ids[ids.length - 1]; await p.locator('#strip button').nth(ids.length - 1).click(); await still(p);
  check((await st(p)).surface === t, 'thumbnail changes the surface'); await shot(p, '4-whole-surface');
  if (await p.locator('#places button').count()) { await p.locator('#places button').first().click(); await still(p); check(await p.locator('#places button[aria-current=true]').count() === 1, 'a place in the list opens'); }

  // deep link, both ways
  const hash = `#s=${ids[0]}&x=2500&y=1800&z=0.8&m=side&light=1&g=1.5&p=2510,1810`;
  p = await open(web + 'site/' + hash); let q = await st(p);
  check(q.surface === ids[0] && q.x === 2500 && q.y === 1800 && q.z === .8 && q.mode === 'side' && q.light && q.gain === 1.5 && q.mark[1] === 1810, 'deep link restores surface, place, zoom, mode, colours and mark'); await shot(p, '5-deep-link-light-ink');
  await p.waitForTimeout(400); const back = await p.evaluate(() => location.hash);
  const p2 = await open(web + 'site/' + back), q2 = await st(p2); check(JSON.stringify(q) === JSON.stringify(q2), 'the address bar gives the same view again');
  await p.context().grantPermissions(['clipboard-read', 'clipboard-write']); await p.click('#copy'); check((await p.evaluate(() => navigator.clipboard.readText())).endsWith(back), 'copy link');
  await p.evaluate(h => { location.hash = h; }, `#s=${ids[1]}&x=1500&y=1500&z=0.5&m=divider`); await still(p); check((await st(p)).surface === ids[1], 'a changed address moves the page');

  // ---- registration: the screen against the source pictures
  const files = d => fs.readdirSync(d), find = (d, id) => files(d).find(f => f.startsWith(id) && !/_small\./.test(f));
  let worst = 0, worstPair = 0;
  for (const id of ids.slice(0, 6)) for (const z of [1, .37]) for (const dpr of [1, 2]) {
    const r = await open(web + `site/#s=${id}&x=2600&y=1700&z=${z}&m=one&light=1`, { deviceScaleFactor: dpr });
    const got = {};
    for (const k of ['before', 'after']) {
      await r.keyboard.down(k[0]); await still(r);
      got[k] = await r.evaluate(async ([src, z]) => {
        const im = new Image(); im.src = src; await im.decode();
        const n = 600, W = canvas.width, H = canvas.height, d = devicePixelRatio, s = z * d, v = viewer.state;
        const mk = () => { const c = document.createElement('canvas'); c.width = c.height = n; return c.getContext('2d', { willReadFrequently: true }); };
        const a = mk(), b = mk(); const X = Math.floor(W / 2) - n / 2, Y = Math.floor(H / 2) - n / 2, ex = W / 2 - n / 2 - X, ey = H / 2 - n / 2 - Y; a.drawImage(canvas, X, Y, n, n, 0, 0, n, n); // screen
        const q = n / s, sw = Math.ceil(q) + 4, x0 = Math.floor(v.x - q / 2) - 2, y0 = Math.floor(v.y - q / 2) - 2;   // same piece of the file
        b.imageSmoothingQuality = 'high';
        b.drawImage(im, x0, y0, sw, sw, (x0 - v.x) * s + n / 2 + ex, (y0 - v.y) * s + n / 2 + ey, sw * s, sw * s);
        const g = c => { const e = c.getImageData(0, 0, n, n).data, o = new Float64Array(n * n); for (let i = 0; i < o.length; i++) o[i] = e[4 * i]; return o; };
        const blur = o => { const r = new Float64Array(n * n); for (let y = 2; y < n - 2; y++) for (let x = 2; x < n - 2; x++) { let t = 0; for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) t += o[(y + i) * n + x + j]; r[y * n + x] = t / 25; } return r; };
        const A = blur(g(a)), B = blur(g(b));
        // least squares: A = g B + c - g (dx Bx + dy By)
        const M = Array.from({ length: 4 }, () => new Float64Array(5));
        for (let y = 5; y < n - 5; y++) for (let x = 5; x < n - 5; x++) { const i = y * n + x; if (B[i] < 40 || B[i] > 230) continue; const row = [B[i], 1, (B[i + 1] - B[i - 1]) / 2, (B[i + n] - B[i - n]) / 2, A[i]]; for (let p = 0; p < 4; p++) for (let q = 0; q < 5; q++) M[p][q] += row[p] * row[q]; }
        for (let p = 0; p < 4; p++) for (let r = 0; r < 4; r++) if (r !== p) { const f = M[r][p] / M[p][p]; for (let q = p; q < 5; q++) M[r][q] -= f * M[p][q]; }
        const u = M.map((r, i) => r[4] / r[i]); return [-u[2] / u[0] / s, -u[3] / u[0] / s];   // shift in picture pixels
      }, [web + k + '/' + find(k === 'before' ? beforeDir : afterDir, id), z]);
      await r.keyboard.up(k[0]);
    }
    const e = Math.max(...Object.values(got).flat().map(Math.abs)) * z * dpr, d = Math.max(...got.before.map((x, i) => Math.abs(x - got.after[i])));
    worst = Math.max(worst, e); worstPair = Math.max(worstPair, d);
    await r.context().close();
  }
  check(worstPair < .5, 'before and after stay registered', `largest shift between them ${worstPair.toFixed(3)} picture pixels`);
  check(worst < 1, 'the screen agrees with the source pictures', `largest shift ${worst.toFixed(3)} screen pixels`);

  // ---- from disk
  p = await open(disk); check((await st(p)).failed === 0 && (await strip(p, 200).catch(() => 'tainted')) !== '', 'opens from disk (file://)');
  await p.keyboard.press('2'); await still(p); await p.keyboard.press(']'); await still(p); await p.waitForTimeout(400); q = await st(p);
  check(p.url().includes('m=side') && p.url().includes(q.surface), 'from disk: keys work and the address follows');
  const f2 = await open(p.url()); check((await st(f2)).surface === q.surface, 'from disk: deep link works');

  // ---- phone and dark interface
  p = await open(web + 'site/', { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }); await shot(p, '6-phone');
  check(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'phone: nothing wider than the screen');
  const sb = await p.locator('#stage').boundingBox(), cdp = await p.context().newCDPSession(p), T = (type, ...pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
  let z0 = await st(p); const mx = sb.x + 100, my = sb.y + 150;
  await T('touchStart', [mx - 30, my], [mx + 30, my]); await T('touchMove', [mx - 50, my], [mx + 50, my]); await T('touchMove', [mx - 60, my], [mx + 60, my]); await T('touchEnd'); await still(p);
  check(near((await st(p)).z / z0.z, 2, .05), 'phone: pinch zooms', ((await st(p)).z / z0.z).toFixed(2));
  z0 = await st(p); await T('touchStart', [mx, my]); await T('touchMove', [mx - 10, my - 40]); await T('touchMove', [mx - 10, my - 80]); await p.waitForTimeout(150); await T('touchEnd'); await still(p);
  check(near((await st(p)).y - z0.y, 80 / z0.z, 4), 'phone: one finger moves the picture');
  z0 = await st(p); await T('touchStart', [sb.x + sb.width / 2, my]); await T('touchMove', [sb.x + sb.width / 2 + 60, my]); await T('touchEnd'); await still(p);
  check(near((await st(p)).div, .5 + 60 / sb.width, .01) && (await st(p)).x === z0.x, 'phone: divider follows the finger');
  await p.waitForTimeout(400); await p.tap('[data-mode=side]'); await still(p); check((await st(p)).mode === 'side', 'phone: buttons answer a tap'); await shot(p, '7-phone-side'); await p.evaluate(() => scrollTo(0, 1e5)); await p.waitForTimeout(200); await shot(p, '8-phone-below');
  p = await open(web + 'site/', { colorScheme: 'dark' }); await shot(p, '9-dark');
  check(!problems.length, 'no console errors, failed or external requests', [...new Set(problems)].slice(0, 5).join(' | '));
  await browser.close(); server.close(); console.log(bad ? `${bad} FAILED` : 'all passed'); process.exit(bad ? 1 : 0);
})().catch(e => { console.error(e); process.exit(1); });
