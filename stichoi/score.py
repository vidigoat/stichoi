"""How many letters of a known text can be read in an ink picture: a score for ink models that needs no hand-drawn labels."""
import numba as nb
import numpy as np

from .align import STANDS, needed, place
from .alphabet import UNKNOWN
from .reader import FRAME, read


def freely(p):
    """What the reader reads without knowing the text: letters and their steps."""
    b = p.argmax(1)
    at = [i for i in range(len(b)) if b[i] < 24 and (i == 0 or b[i] != b[i - 1])]
    return b[at].astype(np.uint8), np.array(at, int)


@nb.njit(cache=True)
def right(a, b):
    """(letters of `a` read right in `b`, edits) in the alignment with the fewest edits. Letters unknown to the editors cost nothing."""
    n, m = len(a), len(b)
    d, q = np.zeros((n + 1, m + 1)), np.zeros((n + 1, m + 1))
    for j in range(m + 1):
        d[0, j] = j
    for i in range(1, n + 1):
        free = a[i - 1] == 24
        d[i, 0] = d[i - 1, 0] + (0 if free else 1)
        for j in range(1, m + 1):
            same = a[i - 1] == b[j - 1]
            c = (d[i - 1, j - 1] + (0 if same or free else 1), -q[i - 1, j - 1] - same)
            u = (d[i - 1, j] + (0 if free else 1), -q[i - 1, j])
            l = (d[i, j - 1] + 1, -q[i, j - 1])
            e = c if c <= u and c <= l else (u if u <= l else l)
            d[i, j], q[i, j] = e[0], -e[1]
    return q[n, m], d[n, m]


def score(net, pictures, text, spots, trials=20, seed=0):
    """Score several pictures of one surface on one column. `pictures`: list of Picture; `spots`: for each, (x, width) of the column in pixels of the
    picture as given, or None. The column is set on every picture, and the best placing says where the lines are, as shares of the surface.
    Returns None if the text stands on none of them, else a dict: `by` (index of the picture that placed it) and one row per firm line:
    line, letters known, and per picture letters read right, edits, and letters read right by chance."""
    lines = [read(net, p) for p in pictures]
    got = [place(net, p, text, *s, lines=l) if s else None for p, s, l in zip(pictures, spots, lines)]
    good = [i for i, g in enumerate(got) if g and g[1]["stands"] >= STANDS and g[1]["firm"] >= needed(g[1])]
    if not good:
        return None
    by = max(good, key=lambda i: got[i][1]["stands"])
    rng, h0, w0 = np.random.default_rng(seed), *pictures[by].full
    out = []
    for r in got[by][0]:
        g = text[r["line"]]
        known = int((g != UNKNOWN).sum())
        if not r["firm"] or known < 4:
            continue
        x, y = (np.array([l[k] for l in r["letters"]]) for k in "xy")
        half = np.median(np.abs(np.diff(x))) * 1.2 if len(x) > 1 else 200.
        row = dict(line=r["line"], known=known, right=[], edits=[], chance=[])
        mixed = [g.copy() for _ in range(trials)]
        for m in mixed:
            m[m < 24] = rng.permutation(m[m < 24])
        for p, ls in zip(pictures, lines):
            f = p.scale * p.full[1] / w0, p.scale * p.full[0] / h0
            a, b, mid = (x.min() - half) * f[0], (x.max() + half) * f[0], x.mean() * f[0]
            if p.mirrored:
                a, b, mid = p.a.shape[1] - b, p.a.shape[1] - a, p.a.shape[1] - mid
            near = [(abs(l.at(mid) - np.interp(mid, np.sort(x * f[0]), y[np.argsort(x)] * f[1])), i) for i, l in enumerate(ls)
                    if l.x0 <= mid < l.x0 + len(l.y)]
            if not near or min(near)[0] > 30:
                free = np.zeros(0, np.uint8)
            else:
                l = ls[min(near)[1]]
                c, at = freely(l.p)
                at = l.x0 + at * FRAME
                free = c[(at >= a) & (at <= b)]
            q, e = right(g, free)
            row["right"].append(int(q))
            row["edits"].append(int(e))
            row["chance"].append(round(float(np.mean([right(m, free)[0] for m in mixed])), 2))
        out.append(row)
    return dict(by=by, lines=out, placed=[g and dict(g[1]) for g in got])
