"""Setting a known transcription on the picture, letter by letter."""
import numba as nb
import numpy as np

from .alphabet import UNKNOWN
from .picture import HEIGHT, ABOVE, Picture
from .reader import FRAME, evidence, read

TRIALS, STANDS = 12, 5.                                              # shuffled texts tried on each column, and how far above them the real one must stand
FIRM, FEWEST = 1., 4                                                    # support a line needs, and lines that must share a left margin, before places are trusted
_NO = -9.


@nb.njit(cache=True)
def _path(r, g):
    """Best way to write letters g along steps r (log probability against the best class). Either end is free, 24 is any letter.
    Returns the score and the first and last step of each letter."""
    steps, k_, low = len(r), len(g), -1e9
    states = 2 * k_ - 1                                                 # letter, space, letter, ...
    d, back = np.full((steps, states), low), np.zeros((steps, states), np.int32)
    best, end = low, 0
    for t in range(steps):
        for s in range(states):
            k = s // 2
            e = r[t, 24] if s % 2 else (r[t, g[k]] if g[k] < 24 else -.7)
            m, p = low, -1
            if s == 0:
                m, p = 0., -2
            if t > 0:
                if d[t - 1, s] > m:
                    m, p = d[t - 1, s], s
                if s > 0 and d[t - 1, s - 1] > m:
                    m, p = d[t - 1, s - 1], s - 1
                if s > 1 and s % 2 == 0 and g[k] != g[k - 1] and d[t - 1, s - 2] > m:
                    m, p = d[t - 1, s - 2], s - 2
            d[t, s] = m + e + (1.2 if (s % 2 == 0 and p != s) else 0)
            back[t, s] = p
        if d[t, states - 1] > best:
            best, end = d[t, states - 1], t
    f = np.full((k_, 2), -1, np.int32)
    t, s = end, states - 1
    while True:
        if s % 2 == 0:
            if f[s // 2, 1] < 0:
                f[s // 2, 1] = t
            f[s // 2, 0] = t
        p = back[t, s]
        if p == -2 or t == 0:
            break
        s, t = p, t - 1
    return best, f


@nb.njit(cache=True)
def _spaced(fit, ink, pitch, loose, left):
    """Centres of the letters: fit[k, t] is how well letter k sits at step t. Neighbours stand about `pitch` steps apart, and ink passed over costs
    `left` per step, also before the first and after the last letter."""
    k_, n = fit.shape
    d, back = np.full((k_, n), -1e9), np.zeros((k_, n), np.int32)
    c = np.zeros(n + 1)
    for t in range(n):
        c[t + 1] = c[t] + ink[t]
    far = int(4 * pitch)
    for t in range(n):
        d[0, t] = fit[0, t] - left * c[max(t - 1, 0)]
    for k in range(1, k_):
        for t in range(3, n):
            m, p = -1e9, 0
            for g in range(3, min(far, t) + 1):
                u = t - g
                passed = c[t - 1] - c[u + 2] if g > 3 else 0.
                v = d[k - 1, u] - .5 * (np.log(g / pitch) / loose) ** 2 - left * passed
                if v > m:
                    m, p = v, u
            d[k, t], back[k, t] = m + fit[k, t], p
    out = np.zeros(k_, np.int32)
    for t in range(n):
        d[-1, t] -= left * (c[n] - c[min(t + 2, n)])
    out[-1] = d[-1].argmax()
    for k in range(k_ - 1, 0, -1):
        out[k - 1] = back[k, out[k]]
    return out


EMPTY, LEFT = 3., .3                                                    # cost of a letter where nothing is written, and of a step of ink left out


def _refine(p, g, f, begin=None, wide=9.):
    """Better places for the letters g than the steps f that the line was chosen by: spacing counts, and a letter the reader mistakes for another
    costs a fixed amount instead of pushing its neighbours together. `begin` is the step where the margin puts the first letter, `wide` a letter's width."""
    a, b = int(f[0, 0]) - 45, int(f[-1, 1]) + 45
    if begin is not None:
        a, b = min(a, int(begin - 2 * wide)), max(b, int(begin + 1.2 * wide * len(g)))
    a, b = max(a, 0), min(b, len(p))
    q = p[a:b]
    near = np.maximum(q, np.maximum(np.vstack([q[1:], q[-1:]]), np.vstack([q[:1], q[:-1]])))
    some = near[:, :24].max(1)
    x = np.array([t for t in evidence(q)[2] if t >= 0])
    pitch = float(np.clip(np.median(np.diff(x)), 6, 16)) if len(x) > 3 else 9.
    fit = np.stack([np.log((near[:, c] + .02) / (some + .02)) + 1.5 * near[:, c] - EMPTY * (1 - some) if c < 24 else np.full(len(q), -.7) for c in g])
    if begin is not None:
        fit[0] -= .5 * ((np.arange(len(q)) + a - begin) / (.7 * wide)) ** 2
    t = _spaced(fit.astype(np.float64), (1 - q[:, 24]).astype(np.float64), pitch, .45, LEFT) + a
    return np.stack([np.maximum(t - 1, 0), np.minimum(t + 1, len(p) - 1)], 1)


@nb.njit(cache=True)
def _links(z, ys, pitch):
    n, m_ = z.shape
    d, back = z.copy(), -np.ones(z.shape, np.int64)
    for i in range(n):
        for m in range(m_):
            for j in range(i):
                gap = (ys[i] - ys[j]) / pitch
                for q in range(max(0, m - 14), m):
                    v = d[j, q] + z[i, m] - UNEVEN * ((m - q) - gap) ** 2
                    if abs((m - q) - gap) <= max(.8, .22 * gap) and v > d[i, m]:
                        d[i, m], back[i, m] = v, j * m_ + q
    return d, back


UNEVEN = 3.                                                             # cost of a step in the line numbers that disagrees with the page, per line squared
PITCHES = 64. * 1.05 ** np.arange(11)                                     # distances of the lines that are tried, in reading pixels: 4.9 to 7.9 mm


def _chain(z, ys):
    """Rows of writing (heights ys) to line numbers: numbers rise down the page with the page's own spacing. z[row, line] is the support."""
    if not z.size:
        return 0., []
    ys = np.asarray(ys, float)
    d, back = max((_links(z, ys, p) for p in PITCHES), key=lambda r: r[0].max())
    i, m = np.unravel_index(d.argmax(), d.shape)
    top, out = float(d[i, m]), []
    while True:
        out.append((int(i), int(m)))
        p = back[i, m]
        if p < 0:
            return top, out[::-1]
        i, m = p // z.shape[1], p % z.shape[1]


def _trim(g):
    k = np.where(np.asarray(g) != UNKNOWN)[0]
    return (0, np.zeros(0, np.uint8)) if not len(k) else (int(k[0]), np.asarray(g, np.uint8)[k[0]:k[-1] + 1])


def _support(cut, lines, shortest):
    s, paths = np.full((len(cut), len(lines)), _NO), {}
    for i, (_, _, r, _) in enumerate(cut):
        for j, g in enumerate(lines):
            if len(g) >= shortest and 2 * len(g) < len(r):
                v, f = _path(r, g)
                if v > -1e8:
                    s[i, j], paths[i, j] = v / len(g), f
    return s, paths


def place(net, picture, text, x, width, shortest=6, lines=None):
    """Put the lines `text` (arrays of letters) on the column that starts at `x` and is `width` wide, both in pixels of the picture as given.

    Returns the placed lines, each a dict: line (index in text), score (per letter), support (score above what the other lines get),
    letters: list of dicts with index (in the line), letter, seen (how surely the picture alone shows it, 0 to 1), x, y (centre), w, h; and
    a summary with `chain`, the support of the whole column, `chance`, the most that the same lines reach with their letters shuffled, `stands`, how many
    standard deviations the text is above them (STANDS are needed: below that, do not believe the places), and `apart`, the distance of the lines in mm."""
    pic = picture
    k = pic.scale
    lines = read(net, pic) if lines is None else lines
    a = x * k if not pic.mirrored else pic.a.shape[1] - (x + width) * k
    x0 = int(a) - 60
    x1 = x0 + int(width * k) + 120
    cut = []
    for n, l in enumerate(lines):
        i, j = max(0, (x0 - l.x0) // FRAME), min(len(l.p), (x1 - l.x0) // FRAME)
        if j - i < 40:
            continue
        lp = np.log(l.p[i:j] + 1e-6).astype(np.float64)
        cut.append((l, i, lp - lp.max(1, keepdims=True), n))
    ys = [float(np.interp((x0 + x1) / 2, *l.row)) for l, _, _, _ in cut]
    cut = [cut[i] for i in np.argsort(ys)]
    ys = sorted(ys)
    trimmed = [_trim(g) for g in text]
    s, paths = _support(cut, [g for _, g in trimmed], shortest)
    if not (s > _NO).any():
        return [], dict(rows=len(cut), lines=len(text), placed=0, firm=0, chain=0., chance=0., stands=0., apart=None)
    base = np.median(s[s > _NO]) + .25
    z = np.where(s - base < -3, _NO, s - base)
    top, chain = _chain(z, ys)
    trials = [_by_chance(cut, [g for _, g in trimmed], shortest, ys, np.random.default_rng(i)) for i in range(TRIALS)]
    stands = (top - np.mean(trials)) / max(np.std(trials), 1.)
    out = []
    fine = {(i, m): _refine(cut[i][0].p, trimmed[m][1], paths[i, m] + cut[i][1]) for i, m in chain}
    margin = _margin([(ys[i], *_start(cut[i], trimmed[m], fine[i, m]), z[i, m]) for i, m in chain])
    for i, m in chain:
        l, first, _, row = cut[i]
        skip, g = trimmed[m]
        letters, at_steps, on = [], fine[i, m], False
        if margin is not None:                                          # set the line again, with its beginning drawn to the margin
            want = margin[0] + margin[1] * ys[i]
            t = _refine(l.p, g, paths[i, m] + first, (want + skip * margin[2] - l.x0) / FRAME, margin[2] / FRAME)
            if abs(_start(cut[i], trimmed[m], t, margin[2])[0] - want) <= NEAR:
                at_steps, on = t, True
        for q, c in enumerate(g):
            u, v = at_steps[q]
            at = (u + v + 1) / 2 * FRAME
            y = l.y[min(int(at), len(l.y) - 1)]
            fx, fy = pic.to_full(l.x0 + at - .5, y)
            letters.append(dict(index=skip + q, letter=int(c), seen=float(l.p[u:v + 1, c].max()) if c < 24 else 0., x=float(fx), y=float(fy), steps=(int(u), int(v))))
        _boxes(letters, pic, on and z[i, m] >= FIRM)
        _others(letters, l.p)
        out.append(dict(line=m, row=row, firm=bool(on and z[i, m] >= FIRM), score=round(float(s[i, m]), 2), support=round(float(z[i, m]), 2), letters=letters))
    return out, dict(rows=len(cut), lines=len(text), placed=len(out), firm=sum(r["firm"] for r in out), chain=round(top, 1),
                     chance=round(float(max(trials)), 1), stands=round(float(stands), 1), apart=_apart(chain, ys, pic))


def _by_chance(cut, lines, shortest, ys, rng):
    """Support of the column when the known letters of all lines change places with each other."""
    every = rng.permutation(np.concatenate([g[g != UNKNOWN] for g in lines]))
    mixed, at = [], 0
    for g in lines:
        m, n = g.copy(), int((g != UNKNOWN).sum())
        m[g != UNKNOWN] = every[at:at + n]
        mixed.append(m)
        at += n
    s, _ = _support(cut, mixed, shortest)
    if not (s > _NO).any():
        return 0.
    s = np.where(s > _NO, s - np.median(s[s > _NO]) - .25, _NO)
    return _chain(np.where(s < -3, _NO, s), ys)[0]


def _apart(chain, ys, pic):
    """Distance from line to line in mm, from the rows the lines were set on."""
    d = [(ys[i] - ys[j]) / (m - n) for (i, m), (j, n) in zip(chain[1:], chain)]
    return round(float(np.median(d)) / pic.scale * pic.um / 1000, 2) if d else None


def _others(letters, p):
    """What the reader sees in the place of a letter whose neighbours on both sides stand where the text says: `other`, if it is surely
    one letter and not the one of the text. Such a place is not trusted."""
    for a, l, b in zip(letters, letters[1:], letters[2:]):
        if l["letter"] > 23 or a["letter"] > 23 or b["letter"] > 23 or min(a["seen"], b["seen"]) < .5:
            continue
        i, j = a["steps"][1] + 2, b["steps"][0] - 1
        if j - i < 3:
            continue
        q = p[i:j]
        best = q.argmax(1)
        runs = [int(c) for k, c in enumerate(best) if c < 24 and (k == 0 or best[k - 1] != c)]
        if len(runs) == 1 and runs[0] != l["letter"]:
            if q[:, runs[0]].max() >= .9 and q[:, l["letter"]].max() <= .1:
                l["other"], l["sure"] = runs[0], False


TORN = 2.6                                                              # letter widths between two neighbours that cannot be right
NEAR = 70.                                                              # reading pixels, a little under two letters


def needed(summary):
    """How many firm lines a column needs: a quarter of those that could stand on the picture, and FEWEST at least."""
    return max(FEWEST, int(np.ceil(min(summary["rows"], summary["lines"]) / 4)))


def _start(row, line, f, wide=None):
    """Where the line begins, counting lost letters before the first known one, and the width of a letter."""
    l, (skip, g) = row[0], line
    x = l.x0 + f.mean(1) * FRAME
    wide = wide or (float(np.median(np.diff(x))) if len(x) > 1 else 36.)
    return float(x[0]) - skip * wide, wide


def _margin(starts):
    """The left margin that most lines share, as (x at y = 0, slope, letter width), from (y, x, letter width, support) per line. None if too few agree."""
    best = None
    a = np.array(starts, float)
    for i in range(len(a)):
        for j in range(i):
            if a[i, 0] - a[j, 0] < 100:
                continue
            m = (a[i, 1] - a[j, 1]) / (a[i, 0] - a[j, 0])
            if abs(m) > .2:
                continue
            on = np.abs(a[:, 1] - a[i, 1] - m * (a[:, 0] - a[i, 0])) <= .6 * NEAR
            if best is None or a[on, 3].sum() > best[0]:
                best = a[on, 3].sum(), on
    if best is None or best[1].sum() < FEWEST:
        return None
    b = a[best[1]]
    m, x = np.polyfit(b[:, 0], b[:, 1], 1) if np.ptp(b[:, 0]) > 300 else (0., np.median(b[:, 1]))
    return float(x), float(m), float(np.median(b[:, 2]))


def _boxes(letters, pic, firm=True):
    """Width from the distance to the neighbours, height of a letter from the line strip. `sure` marks the better places: the line
    stands firmly on its row, the letter is not squeezed in, and the picture shows it, or shows one of the next two letters on both sides."""
    x = np.array([l["x"] for l in letters])
    d = np.abs(np.diff(x))
    mid = np.median(d) if len(d) else 40 / pic.scale
    for i, l in enumerate(letters):
        near = [min(d[j], 1.6 * mid) for j in (i - 1, i) if 0 <= j < len(d)] or [mid]
        l["sure"] = bool(firm and min(near) >= .4 * mid and (l["seen"] >= .5 or all(any(q["seen"] >= .5 for q in s) for s in (letters[max(i - 2, 0):i], letters[i + 1:i + 3]))))
        l["w"], l["h"] = float(np.mean(near)), .82 * HEIGHT / pic.scale
    for j in np.where(d > TORN * mid)[0]:                               # every letter of the text has a place, so a wide gap means that one part went astray
        for l in letters[:j + 1] if j + 1 < len(letters) / 2 else letters[j + 1:]:
            l["sure"] = False


__all__ = ["place", "needed", "Picture", "ABOVE"]
