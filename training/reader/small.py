import numpy as np, json, numba as nb, bisect
from nic import ncols
from gold import cols, seq

_A = np.load("corpus.npy")
_M = json.load(open("meta.json"))
L = []
META = []
pos = 0


def add(a, name):
    global pos
    META.append((pos, name))
    L.extend([a, np.full(12, 24, np.uint8)])
    pos += len(a) + 12


for m in _M:
    if m[2] == "DCLPH":
        add(_A[m[0] : m[0] + m[1]], m[3] + " | " + m[5])
NL = []  # line starts of the edition, for reporting
C = ncols()
for n in sorted(C):
    add(np.array([x for l in C[n] for x in seq(l)], np.uint8), f"PARIS4 col {n}")
G = cols()
for n in range(9, 23):
    add(np.array([x for l in G[n] for x in seq(l)], np.uint8), f"1667 col {n}")
F = np.concatenate(L).astype(np.uint8)
R = F[::-1].copy()  # R: same library with every text written backwards = chance level


def codes(a):
    c = a[:-2].astype(np.uint16) * 625 + a[1:-1].astype(np.uint16) * 25 + a[2:]
    return np.concatenate([c, np.full(400, 15624, np.uint16)])


CF, CR = codes(F), codes(R)
N = len(F)
ST = [m[0] for m in META]


def name(p):
    return META[bisect.bisect_right(ST, p) - 1][1]


@nb.njit(fastmath=True, cache=True)
def _lk(cur, t, c):
    for i in range(len(cur)):
        cur[i] += t[c[i]]


@nb.njit(fastmath=True, cache=True)
def _mx(m, p, w):
    for i in range(len(m)):
        v = p[i] - w
        m[i] = v if v > m[i] else m[i]


@nb.njit(fastmath=True, cache=True)
def run(C, Tb, off, lens, gap, n, slop, pen):
    """same result as before, written so the processor can vectorise it, in blocks that fit the cache"""
    S = len(lens)
    PAD = 512
    prev = np.zeros(n + 2 * PAD, np.float32)
    cur = np.zeros(n + 2 * PAD, np.float32)
    best = np.float32(0)
    bp = 0
    bs = 0
    BL = 16384
    v = np.zeros(BL, np.float32)
    m = np.zeros(BL, np.float32)
    for s in range(S):
        st = (lens[s - 1] if s else 0) + gap[s]
        sl = min(slop + gap[s] // 6, 8)
        for lo in range(0, n, BL):
            hi = min(n, lo + BL)
            L = hi - lo
            v[:] = 0
            m[:] = 0
            for k in range(off[s], off[s + 1]):
                _lk(v[:L], Tb[k], C[lo + 3 * (k - off[s]) : hi + 3 * (k - off[s])])
            if s:
                for d in range(-sl, sl + 1):
                    _mx(m[:L], prev[PAD + lo - st + d : PAD + hi - st + d], np.float32(pen * abs(d)))
            for p in range(L):
                z = v[p] + m[p]
                cur[PAD + lo + p] = z
                if z > best:
                    best = z
                    bp = lo + p
                    bs = s
        prev, cur = cur, prev
    return best, bp, bs


def tables(segs):
    T = []
    off = [0]
    for W in segs:
        W = np.asarray(W, np.float32)
        if len(W) % 3:
            W = np.vstack([W, np.zeros((3 - len(W) % 3, 25), np.float32)])
        for i in range(0, len(W), 3):
            T.append((W[i][:, None, None] + W[i + 1][None, :, None] + W[i + 2][None, None, :]).reshape(-1))
        off.append(len(T))
    return np.array(T, np.float32), np.array(off)


def best(segs, gaps, slop=2, pen=0.35):
    T, o = tables(segs)
    l = np.array([len(s) for s in segs])
    g = np.array(gaps)
    return run(CF, T, o, l, g, N, slop, pen), run(CR, T, o, l, g, N, slop, pen)


_K = {}


def named(segs, gaps, a, slop=2, pen=0.35):
    """name of the text of match a=(score,place,piece); a match that may touch more than one text is searched again inside each"""
    lo = max(0, a[1] - sum(map(len, segs)) - sum(gaps) - 60)
    hi = min(N - 1, a[1] + 60)
    i, j = bisect.bisect_right(ST, lo) - 1, bisect.bisect_right(ST, hi) - 1
    if i == j:
        return META[i][1], float(a[0]), int(a[2])
    T, o = tables(segs)
    l = np.array([len(s) for s in segs])
    g = np.array(gaps)
    b = None
    for k in range(i, j + 1):
        if k not in _K:
            q = np.concatenate([F[ST[k] : ST[k + 1] if k + 1 < len(ST) else N], np.full(80, 24, np.uint8)])
            _K[k] = (codes(q), len(q))
        r = run(_K[k][0], T, o, l, g, _K[k][1], slop, pen)
        if b is None or r[0] > b[1]:
            b = (META[k][1], float(r[0]), int(r[2]))
    return b


if __name__ == "__main__":
    print(N, len(META))
