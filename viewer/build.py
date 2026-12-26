#!/usr/bin/env python3
"""Build the before/after viewer: a static folder of picture tiles and one index.html.

  python3 build.py --before DIR --after DIR --site site.json --out site

A surface is any picture found in both folders under the same name (endings such as -2.4um, -ds8,
-before and -after are ignored). --pairs DIR does the same for one folder that holds before/ and
after/, or NAME-before.* and NAME-after.*. Needs numpy, opencv-python and pillow. Code: MIT."""
import argparse, csv, html, json, os, re, shutil, sys, time
import cv2, numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
HOLE = 18                          # grey below this = no papyrus
SIDES = (('b', 'before'), ('a', 'after'))
TAIL = re.compile(r'([-_.](before|after|public|improved|ink|ds8|\d+(\.\d+)?um))+$', re.I)
FORMAT = 2                         # raise when the tile layout changes, so old tiles are rebuilt


def pictures(folder, only=None, ignore=None):
    found = {}
    for f in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in ('.png', '.jpg', '.jpeg', '.tif', '.tiff') or (ignore and re.search(ignore, stem)):
            continue
        if only and not re.search(rf'[-_.]{only}$', stem, re.I):
            continue
        name = TAIL.sub('', stem)
        if name in found and os.path.realpath(found[name]) != os.path.realpath(os.path.join(folder, f)):
            print(f'  note: {name} has several pictures in {folder}; using {os.path.basename(found[name])}, not {f}')
        else:
            found[name] = os.path.join(folder, f)
    return found


def windings(name):
    m = re.search(r'w(\d+)(?:-(\d+))?(?!\d)', name)
    return (int(m[1]), int(m[2] or m[1])) if m else None


def shrink(x, w, h):
    return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)


def thumb(pic, papyrus, path, h=116):
    w = max(8, round(pic.shape[1] * h / pic.shape[0]))
    g = shrink(np.clip((pic.astype(np.float32) - 32) / 208, 0, 1), w, h)
    g = np.clip(g * 1.5, 0, 1) ** .8                     # thin strokes fade when made this small
    a = shrink(papyrus.astype(np.float32), w, h)
    Image.fromarray(np.dstack([(g * 255), a * 255]).round().astype(np.uint8), 'LA').save(path, optimize=True)


def tiles(name, files, out, o):
    """Writes out/tiles/NAME and returns what the page needs to know about it."""
    dst = os.path.join(out, 'tiles', name)
    stamp = dict(format=FORMAT, tile=o.tile, quality=o.quality, scale=o.scale, ext=o.format,
                 src=[[os.path.getsize(files[k]), int(os.path.getmtime(files[k]))] for k, _ in SIDES])
    info = os.path.join(dst, 'info.json')
    if os.path.exists(info):
        old = json.load(open(info))
        if old['stamp'] == stamp:
            return old['info'], True
    pic = {}
    for k, word in SIDES:
        pic[k] = cv2.imread(files[k], cv2.IMREAD_GRAYSCALE)
        if pic[k] is None:
            sys.exit(f'{files[k]}: cannot be read')
    if pic['a'].shape != pic['b'].shape:
        sys.exit(f"{name}: before is {pic['b'].shape[::-1]} and after is {pic['a'].shape[::-1]}; they must be the same size")
    H, W = pic['b'].shape
    papyrus = (pic['b'] >= HOLE) | (pic['a'] >= HOLE)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    # 1 = no papyrus, at an eighth of the size, as transparency
    m = shrink(1 - papyrus.astype(np.float32), -(-W // 8), -(-H // 8))
    m = (m * 255).round().astype(np.uint8)
    Image.fromarray(np.dstack([m * 0, m]), 'LA').save(os.path.join(dst, 'mask.png'), optimize=True)
    thumb(pic['a'], papyrus, os.path.join(dst, 'thumb.png'))

    dims, w, h = [], round(W * o.scale), round(H * o.scale)
    while True:
        dims.append((w, h))
        if max(w, h) <= o.tile:
            break
        w, h = -(-w // 2), -(-h // 2)
    param = [cv2.IMWRITE_JPEG_QUALITY, o.quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1] if o.format == 'jpg' else [cv2.IMWRITE_WEBP_QUALITY, o.quality]
    have = []
    for l, (w, h) in enumerate(dims):
        cover = shrink(papyrus.astype(np.float32), w, h) > 0
        nc, nr = -(-w // o.tile), -(-h // o.tile)
        have.append(''.join('1' if cover[r * o.tile:(r + 1) * o.tile, c * o.tile:(c + 1) * o.tile].any() else '0' for r in range(nr) for c in range(nc)))
        for k, _ in SIDES:
            if pic[k].shape != (h, w):
                pic[k] = shrink(pic[k], w, h)
            d = os.path.join(dst, k, str(l))
            os.makedirs(d)
            for i, on in enumerate(have[-1]):
                if on == '1':
                    r, c = divmod(i, nc)
                    t = pic[k][r * o.tile:(r + 1) * o.tile, c * o.tile:(c + 1) * o.tile]
                    cv2.imencode('.' + o.format, t, param)[1].tofile(os.path.join(d, f'{r}_{c}.{o.format}'))
    x = dict(w=W, h=H, have=have, levels=[dict(w=w, h=h, nc=-(-w // o.tile), nr=-(-h // o.tile)) for w, h in dims])
    json.dump(dict(stamp=stamp, info=x), open(info, 'w'))
    return x, False


def surface_table(site, path):
    """Titles and numbers per surface: from site.json ("surfaces": {name: {...}}) and, on top, a CSV.
    CSV columns surface, title, note, order, before_url, after_url are known; every other column is shown as a number."""
    table = {k: dict(v) for k, v in (site.get('surfaces') or {}).items()}
    if path and path.lower().endswith('.json'):
        for k, v in json.load(open(path, encoding='utf-8')).items():
            table.setdefault(k, {}).update(v)
    elif path:
        for row in csv.DictReader(open(path, encoding='utf-8-sig', newline='')):
            t = table.setdefault(row.pop('surface').strip(), {})
            for k, v in row.items():
                if v is None or not v.strip():
                    continue
                if k in ('title', 'note', 'order', 'before_url', 'after_url'):
                    t[k] = v
                else:
                    t.setdefault('numbers', {})[k] = v
    return table


def size(folder):
    n = b = 0
    for d, _, fs in os.walk(folder):
        n += len(fs)
        b += sum(os.path.getsize(os.path.join(d, f)) for f in fs)
    return n, b / 1e6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--before'); p.add_argument('--after'); p.add_argument('--pairs')
    p.add_argument('--site', required=True, help='texts, places and per-surface notes (see README)')
    p.add_argument('--numbers', help='optional CSV or JSON with one row per surface')
    p.add_argument('--out', default='site')
    p.add_argument('--ignore', default='_small$', help='skip pictures whose name matches (default: %(default)s)')
    p.add_argument('--only', nargs='*', help='build only these surfaces')
    p.add_argument('--tile', type=int, default=512, choices=(256, 512, 1024))
    p.add_argument('--format', default='jpg', choices=('jpg', 'webp'))
    p.add_argument('--quality', type=int, default=60)
    p.add_argument('--scale', type=float, default=.625, help='size of the sharpest tiles relative to the pictures (default: %(default)s)')
    p.add_argument('--copy-full', action='store_true', help='also copy the full pictures into the site, for download')
    p.add_argument('--threads', type=int, default=1)
    o = p.parse_args()
    cv2.setNumThreads(o.threads)
    if not 0 < o.scale <= 1:
        p.error('--scale must be above 0 and at most 1')
    if o.pairs:
        d = [os.path.join(o.pairs, w) for _, w in SIDES]
        src = {k: pictures(x, ignore=o.ignore) for (k, _), x in zip(SIDES, d)} if all(map(os.path.isdir, d)) else \
              {k: pictures(o.pairs, only=w, ignore=o.ignore) for k, w in SIDES}
    elif o.before and o.after:
        src = dict(b=pictures(o.before, ignore=o.ignore), a=pictures(o.after, ignore=o.ignore))
    else:
        p.error('give --before and --after, or --pairs')
    site = json.load(open(o.site, encoding='utf-8'))
    table = surface_table(site, o.numbers)
    names = [n for n in src['a'] if n in src['b'] and (not o.only or n in o.only)]
    for n in sorted(set(src['a']) - set(src['b'])):
        print(f'  note: {n} has no before picture, left out')
    if not names:
        sys.exit('no picture is in both folders under the same name')
    bad = [n for n in names if not re.fullmatch(r'[\w.-]+', n)]
    if bad:
        sys.exit(f'names may hold only letters, digits, dot, dash and underscore: {bad}')
    key = lambda n: (float(table.get(n, {}).get('order', 'inf')), windings(n) or (10 ** 6, 0), n)
    names.sort(key=key)
    os.makedirs(o.out, exist_ok=True)
    total, surfaces = 0, []
    for i, n in enumerate(names):
        t0, t = time.time(), table.get(n, {})
        x, kept = tiles(n, {k: src[k][n] for k in 'ba'}, o.out, o)
        w = windings(n)
        span = w and (f'{w[0]}' if w[0] == w[1] else f'{w[0]}\u2013{w[1]}')
        x = dict(x, id=n, title=t.get('title') or (f'Windings {span}' if w else n), short=t.get('short') or t.get('title') or (f'w{span}' if w else n),
                 note=t.get('note', ''), numbers=[[a, str(b)] for a, b in (t.get('numbers') or {}).items()])
        for k, word in SIDES:
            u = t.get(word + '_url') or (site.get(word + '_url') or '').replace('{surface}', n)
            if o.copy_full:
                u = f'full/{n}-{word}{os.path.splitext(src[k][n])[1].lower()}'
                os.makedirs(os.path.join(o.out, 'full'), exist_ok=True)
                shutil.copyfile(src[k][n], os.path.join(o.out, u))
            x[word + '_url'] = u
        surfaces.append(x)
        files, mb = size(os.path.join(o.out, 'tiles', n))
        total += mb
        print(f"{i + 1:3}/{len(names)}  {n}  {x['w']} x {x['h']}  {mb:6.1f} MB  {files} files  " + ('kept' if kept else f'{time.time() - t0:.0f} s'), flush=True)
    for d in os.listdir(os.path.join(o.out, 'tiles')):
        if d not in names:
            print(f'  note: tiles/{d} is not used by the page; delete it to save space')
    for q in site.get('places') or []:
        if q['surface'] not in names:
            print(f"  note: the place \"{q['caption']}\" is on {q['surface']}, which is not in this build; left out")
    data = {k: site.get(k, '') for k in ('title', 'what', 'measured', 'caveat', 'licence')}
    data.update(start=site.get('start', 0), links=site.get('links') or [], places=[q for q in site.get('places') or [] if q['surface'] in names],
                before_name=site.get('before_name', ''), after_name=site.get('after_name', ''),
                um_per_px=site.get('um_per_px', 19.2), tile=o.tile, ext=o.format, surfaces=surfaces)
    for k in ('title', 'licence'):
        if not data[k]:
            sys.exit(f'{o.site} needs "{k}"')
    for k in ('what', 'measured', 'caveat'):
        if 'TO FILL' in data[k] or not data[k]:
            print(f'  WARNING: "{k}" in {o.site} is still empty or a placeholder')
    read = lambda f: open(os.path.join(HERE, 'page', f), encoding='utf-8').read()
    part = dict(TITLE=html.escape(data['title']), DESCRIPTION=html.escape(data['what'], quote=True), CSS=read('page.css'),
                DATA=json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c'), JS=read('page.js'))
    page = re.sub(r'\{\{(\w+)\}\}', lambda m: part[m[1]], read('index.html'))
    open(os.path.join(o.out, 'index.html'), 'w', encoding='utf-8').write(page)
    open(os.path.join(o.out, '.nojekyll'), 'w').close()       # GitHub Pages: serve the files as they are
    print(f'{len(names)} surfaces, {total:.0f} MB of tiles' + (f', {size(os.path.join(o.out, "full"))[1]:.0f} MB of full pictures' if o.copy_full else '') + f': {o.out}/index.html')


if __name__ == '__main__':
    main()
