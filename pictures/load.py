"""Load the clearer ink pictures of PHerc. Paris. 4 and go from picture pixels to the scan and back. Needs numpy and opencv only.

As a library:
    import load
    load.surfaces()                                       # names of the 28 surfaces
    a, hole = load.load(name)                             # whole picture, 0..1, downloaded once; hole is True where the surface has no data
    a, hole = load.load(name, 'public', box=(x, y, w, h)) # the organisers' picture instead of ours; downloaded once
    xyz = load.to_xyz(name, px, py)                       # scan voxels of volume 20260411134726 (2.4 um), NaN in holes
    px, py, um = load.to_pixel(name, x, y, z)             # nearest picture pixel and its distance in micrometres
    load.compare(name, (x, y, w, h), 'out.png')           # organisers' picture on the left, ours on the right

On the command line:
    python load.py list
    python load.py crop    NAME X Y W H OUT.png [ours|public]
    python load.py xyz     NAME PX PY
    python load.py pixel   NAME X Y Z
    python load.py compare NAME X Y W H OUT.png

Pixels count from 0, x to the right and y down; a whole number is the middle of a pixel. One pixel is 19.2 um.
Positions come from the published mesh of the surface. It is read piece by piece from the public bucket, so only a few MB are downloaded."""
import os, sys, csv, time, struct, hashlib, functools, http.client, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get('PARIS4_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'paris4-ink'))
OURS = os.environ.get('PARIS4_OURS', 'https://github.com/vidigoat/stichoi/raw/pictures/')   # where our pictures are
BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
VOLUME = '20260411134726'
UM_PER_PX, UM_PER_VOXEL = 19.2, 2.4
STEP = 20                                                 # rows between the rows read first by to_pixel


# ---------------------------------------------------------------- pictures
def index(folder=HERE):
    """the rows of index.csv, by surface"""
    with open(os.path.join(folder, 'index.csv'), encoding='utf-8') as f: return {r['surface']: r for r in csv.DictReader(f)}


def surfaces(folder=HERE):
    """names of the surfaces"""
    return sorted(index(folder))


def public_path(name):
    """path on the bucket of the organisers' ink picture that ours starts from"""
    return (f'PHercParis4/segments/{name}/ink-detection/downsampled/PHercParis4-{name[:14]}-2.4um-0.22m-78keV-volume-{VOLUME}'
            '-20260417190342-new_canon_autoresearch_recipe-tile256-stride128-ds8.jpg')


def volume_path(name):
    """path on the bucket of the flattened scan (surface volume) that our small models look at"""
    return f'PHercParis4/segments/{name}/surface-volumes/2.4um-0.22m-78keV-volume-{VOLUME}.zarr/'


def picture_file(name, kind='ours', folder=HERE):
    """local file of a picture: ours from the folder if it is there, else downloaded once into the cache folder and checked"""
    f = os.path.join(folder, name + '.jpg')
    if kind != 'public' and os.path.exists(f): return f
    f = os.path.join(CACHE, name + ('_public.jpg' if kind == 'public' else '.jpg'))
    if not os.path.exists(f):
        if name not in index(folder): raise ValueError(f'{name}: not one of the surfaces; see "python load.py list"')
        os.makedirs(CACHE, exist_ok=True)
        d = _get(public_path(name)) if kind == 'public' else _get(name + '.jpg', root=OURS)
        if kind != 'public' and hashlib.sha256(d).hexdigest() != index(folder)[name]['sha256']: raise OSError(f'{name}: the download is not the file named in index.csv')
        with open(f + '.part', 'wb') as o: o.write(d)
        os.replace(f + '.part', f)
    return f


def grey(name, kind='ours', folder=HERE):
    """the stored picture, 8 bit: 0 is a hole, 36 no ink, 235 the most ink"""
    f = picture_file(name, kind, folder); a = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if a is None: raise FileNotFoundError(f)
    return a


def load(name, kind='ours', box=None, folder=HERE):
    """(picture as float32 from 0 to 1, hole mask). box = (x, y, w, h) in pixels. A whole surface needs about 1 GB as float."""
    a = grey(name, kind, folder)
    if box is not None: a = crop(a, box).copy()
    hole = a < 18
    f = a.astype(np.float32); f -= 36; f /= 199; np.clip(f, 0, 1, out=f); f[hole] = 0
    return f, hole


def crop(a, box):
    """part of a picture; box = (x, y, w, h) must lie inside it"""
    x, y, w, h = map(int, box); H, W = a.shape[:2]
    if w < 1 or h < 1 or x < 0 or y < 0 or x + w > W or y + h > H: raise ValueError(f'box {box} is not inside the picture ({W} x {H} pixels)')
    return a[y:y + h, x:x + w]


def compare(name, box, out=None, folder=HERE):
    """the organisers' picture and ours of the same crop side by side; returns the picture"""
    P = []
    for k, t in [('public', "organisers'"), ('ours', 'ours')]:
        a = crop(grey(name, k, folder), box); bar = np.full((28, a.shape[1]), 255, np.uint8)
        cv2.putText(bar, t, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, 0, 1, cv2.LINE_AA)
        P += [np.vstack([bar, a]), np.full((a.shape[0] + 28, 8), 255, np.uint8)]
    p = np.hstack(P[:-1])
    if out and not cv2.imwrite(out, p): raise OSError('could not write ' + out)
    return p


# ---------------------------------------------------------------- mesh
def _get(path, lo=None, hi=None, root=BUCKET):
    r = urllib.request.Request(root + path, headers={} if lo is None else {'Range': f'bytes={lo}-{hi - 1}'})
    for k in range(6):
        try:
            with urllib.request.urlopen(r, timeout=120) as f: d = f.read()
            if lo is None or len(d) == hi - lo: return d
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): raise FileNotFoundError(root + path) from None
        except (OSError, http.client.HTTPException): pass          # cut off or refused for a moment: try again
        time.sleep(1 + k)
    raise OSError('download failed: ' + root + path)


@functools.lru_cache(None)
def _mesh(name):
    """(path up to the axis letter, rows, columns, first data byte). The files are plain float32 TIFFs in one strip, so rows can be read alone."""
    p = f'PHercParis4/segments/{name}/mesh/{name[:14]}-on-{VOLUME}-2.4um.tifxyz/'
    o = struct.unpack('<I', _get(p + 'x.tif', 4, 8))[0]; n = struct.unpack('<H', _get(p + 'x.tif', o, o + 2))[0]; d = _get(p + 'x.tif', o + 2, o + 2 + 12 * n); T = {}
    for i in range(n):
        tag, typ, _ = struct.unpack('<HHI', d[12 * i:12 * i + 8]); T[tag] = struct.unpack('<H' if typ == 3 else '<I', d[12 * i + 8:12 * i + (10 if typ == 3 else 12)])[0]
    if T[258] != 32 or T[259] != 1 or T[339] != 3 or T[278] < T[257]: raise ValueError('mesh file of an unexpected kind: ' + p)
    return p, T[257], T[256], T[273]


def _rows(name, runs):
    """mesh rows as {row: (columns, 3) array} for a list of (first, last + 1)"""
    p, H, W, o = _mesh(name); J = [(a, b, c) for a, b in runs for c in 'xyz']
    with ThreadPoolExecutor(8) as e: D = list(e.map(lambda j: np.frombuffer(_get(p + j[2] + '.tif', o + j[0] * W * 4, o + j[1] * W * 4), '<f4').reshape(-1, W), J))
    R = {}
    for i in range(0, len(J), 3):
        q = np.stack(D[i:i + 3], -1); q[(q <= 0).any(-1)] = np.nan
        for k in range(len(q)): R[J[i][0] + k] = q[k]
    return R


def _grid(p): return ((np.asarray(p, float) + .5) * 8 - .5) / 20    # picture pixel -> mesh point: 8 voxels a pixel, 20 voxels a mesh step
def _pixel(g): return (np.asarray(g, float) * 20 + .5) / 8 - .5


def to_xyz(name, px, py):
    """scan position (x, y, z in voxels of volume 20260411134726) of picture pixels; numbers or arrays. NaN where the mesh has a hole."""
    px, py = np.broadcast_arrays(np.asarray(px, float), np.asarray(py, float)); _, H, W, _ = _mesh(name)
    if ((px < -.5) | (py < -.5) | (px > W * 2.5 - .5) | (py > H * 2.5 - .5)).any(): raise ValueError(f'pixel outside the picture ({W * 5 // 2} x {H * 5 // 2})')
    if not px.size: return np.zeros(px.shape + (3,))
    gx, gy = np.clip(_grid(px), 0, W - 1).ravel(), np.clip(_grid(py), 0, H - 1).ravel()
    x0, y0 = np.minimum(gx.astype(int), W - 2), np.minimum(gy.astype(int), H - 2); fx, fy = (gx - x0)[:, None], (gy - y0)[:, None]
    need = np.unique(np.concatenate([y0, y0 + 1])); cut = np.split(need, np.where(np.diff(need) > 1)[0] + 1)
    R = _rows(name, [(int(c[0]) + i, min(int(c[-1]) + 1, int(c[0]) + i + 64)) for c in cut for i in range(0, len(c), 64)])
    q = lambda y, x: np.array([R[a][b] for a, b in zip(y, x)], float)
    # a corner with no weight must not turn a good point into a hole
    v = sum(np.where(w > 0, w * q(y, x), 0) for w, y, x in (((1 - fx) * (1 - fy), y0, x0), (fx * (1 - fy), y0, x0 + 1), ((1 - fx) * fy, y0 + 1, x0), (fx * fy, y0 + 1, x0 + 1)))
    return v.reshape(px.shape + (3,))


@functools.lru_cache(1)
def _coarse(name):
    _, H, W, _ = _mesh(name); r = sorted(set(range(0, H, STEP)) | {H - 1}); R = _rows(name, [(i, i + 1) for i in r]); return r, np.stack([R[i] for i in r])


def to_pixel(name, x, y, z):
    """nearest place of the surface: (px, py, distance in micrometres). A distance above some 100 um means that the point is not on this surface.
    The first call for a surface reads about 20 MB, later ones less."""
    t = np.array([x, y, z], np.float32); r, C = _coarse(name); best = (np.inf, 0, 0); _, H, W, _ = _mesh(name)
    # distance to the straight line between neighbouring coarse rows; where one end is a hole, to the other end
    D = np.full((len(r) - 1, W), np.inf, np.float32)
    for i in range(len(r) - 1):
        a, b = C[i], C[i + 1]; e = b - a; f = np.clip(((t - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-6), 0, 1); d = ((a + f[:, None] * e - t) ** 2).sum(-1)
        D[i] = np.fmin(np.fmin(d, ((a - t) ** 2).sum(-1)), ((b - t) ** 2).sum(-1))
    D[np.isnan(D)] = np.inf
    if not np.isfinite(D).any(): raise ValueError('empty mesh')
    for _ in range(4):                                    # the few best places, each looked at closely: turns of the scroll lie near each other
        i, j = np.unravel_index(D.argmin(), D.shape); d0 = float(D[i, j]) ** .5
        if not np.isfinite(d0) or d0 > best[0] + 100: break
        a, b = max(0, r[i] - 10), min(H, r[i + 1] + 11); l, m = max(0, j - 40), min(W, j + 41); R = _rows(name, [(a, b)])
        Q = np.stack([R[k][l:m] for k in range(a, b)]); d = ((Q - t) ** 2).sum(-1); d[np.isnan(d)] = np.inf
        if np.isfinite(d.min()):
            u, v = np.unravel_index(d.argmin(), d.shape); s = (float(d[u, v]) ** .5, v + l, u + a)
            for ya, xa in ((u - 1, v - 1), (u - 1, v), (u, v - 1), (u, v)):      # the four cells around the nearest mesh point, in steps of 1/20
                if ya < 0 or xa < 0 or ya + 1 >= Q.shape[0] or xa + 1 >= Q.shape[1]: continue
                f = np.linspace(0, 1, 21); fy, fx = f[:, None, None], f[None, :, None]; c = Q[ya:ya + 2, xa:xa + 2].astype(float)
                k = np.sqrt((((1 - fy) * ((1 - fx) * c[0, 0] + fx * c[0, 1]) + fy * ((1 - fx) * c[1, 0] + fx * c[1, 1]) - t) ** 2).sum(-1))
                if np.isfinite(k).all() and k.min() < s[0]: p, q = np.unravel_index(k.argmin(), k.shape); s = (float(k[p, q]), xa + l + f[q], ya + a + f[p])
            best = min(best, s)
        D[max(0, i - 1):i + 2, max(0, j - 40):j + 41] = np.inf
    return float(_pixel(best[1])), float(_pixel(best[2])), best[0] * UM_PER_VOXEL


# ---------------------------------------------------------------- command line
def main(a):
    if a[:1] == ['list']: print('\n'.join(surfaces()))
    elif a[:1] == ['crop'] and len(a) in (7, 8):
        if not cv2.imwrite(a[6], crop(grey(a[1], *a[7:]), a[2:6])): raise OSError('could not write ' + a[6])
    elif a[:1] == ['compare'] and len(a) == 7: compare(a[1], tuple(map(int, a[2:6])), a[6])
    elif a[:1] == ['xyz'] and len(a) == 4: print(*to_xyz(a[1], float(a[2]), float(a[3])).round(1).tolist())
    elif a[:1] == ['pixel'] and len(a) == 5: x, y, d = to_pixel(a[1], *map(float, a[2:])); print(f'{x:.1f} {y:.1f}   distance {d:.0f} um')
    else: sys.exit(__doc__)


if __name__ == '__main__': main(sys.argv[1:])
