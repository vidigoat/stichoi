import numpy as np, numba as nb, json, bisect

A = np.load("corpus.npy")
META = json.load(open("meta.json"))
NCORP = len(A)
from gold import cols as _c, seq as _s

_g = np.array(
    [x for n in range(9, 23) for l in _c()[n] for x in _s(l)] + [24] * 20, np.uint8
)  # PHerc. 1667 edition goes last: positions >= NCORP
META.append([NCORP, len(_g), "TEST", "PHerc1667", "edition", ""])
A = np.concatenate([A, _g])
ST = [m[0] for m in META]
C3 = A[:-2].astype(np.uint16) * 625 + A[1:-1].astype(np.uint16) * 25 + A[2:]
C3 = np.concatenate([C3, np.full(80, 15624, np.uint16)])


@nb.njit(parallel=True, fastmath=True, cache=True)
def _ls(C, Tb, n, out):
    K = Tb.shape[0]
    T = 512
    B = (n + T - 1) // T
    for b in nb.prange(T):
        lo = b * B
        hi = min(n, lo + B)
        for p in range(lo, hi):
            out[p] = Tb[0, C[p]]
        for k in range(1, K):
            t = Tb[k]
            for p in range(lo, hi):
                out[p] += t[C[p + 3 * k]]


def linescore(corp, W, out):
    L = len(W)
    if L % 3:
        W = np.vstack([W, np.zeros((3 - L % 3, 25), np.float32)])
    Tb = np.stack(
        [(W[i][:, None, None] + W[i + 1][None, :, None] + W[i + 2][None, None, :]).reshape(-1) for i in range(0, len(W), 3)]
    ).astype(np.float32)
    _ls(C3, Tb, len(out), out)


@nb.njit(parallel=True, fastmath=True, cache=True)
def chain(prev, cur, step, slop, pen, out):
    # out[p]=cur[p]+max over prev[p-step+d], |d|<=slop
    n = cur.shape[0]
    for p in nb.prange(n):
        m = np.float32(0)  # a line may also start a fresh match
        for d in range(-slop, slop + 1):
            q = p - step + d
            if q >= 0:
                v = prev[q] - pen * abs(d)
                if v > m:
                    m = v
        out[p] = cur[p] + m


def search(lines, slop=3, pen=0.35, corp=A, top=5, limit=None):
    """lines: list of (L,25) log-odds arrays, consecutive. Returns best (score,endpos)"""
    n = len(corp)
    prev = None
    best = []
    buf = np.empty(n, np.float32)
    out = np.empty(n, np.float32)
    allm = []
    for i, W in enumerate(lines):
        linescore(corp, W.astype(np.float32), buf)
        if prev is None:
            prev = buf.copy()
        else:
            chain(prev, buf, len(lines[i - 1]), slop, pen, out)
            prev, out = out, prev
    r = prev if limit is None else prev[:limit]
    idx = np.argpartition(r, -4000)[-4000:]
    idx = idx[np.argsort(-r[idx])]
    got = []
    for p in idx:
        if all(abs(int(p) - q) > 300 for _, q in got):
            got.append((float(r[p]), int(p)))
            if len(got) >= top:
                break
    return got


def where(p):
    m = META[bisect.bisect_right(ST, p) - 1]
    return m[2], m[3], m[4][:50], m[5]


AL = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ|"


def show(p, k=120):
    return "".join(AL[c] for c in A[p : p + k])


BG = np.bincount(A[A < 24], minlength=24) / (A < 24).sum()


def onehot(obs, acc):
    """obs int letters, 24=blank -> log-odds rows"""
    W = np.zeros((len(obs), 25))
    for j, o in enumerate(obs):
        if o < 24:
            pm = acc * BG[o] + (1 - acc) / 24
            W[j, :24] = np.log((1 - acc) / 24 / pm)
            W[j, o] = np.log((acc + (1 - acc) / 24) / pm)
            W[j, 24] = -0.3
    return W
