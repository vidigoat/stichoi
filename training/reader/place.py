"""place each edition line on the picture letter by letter"""

import sys

MODEL = sys.argv[1] if len(sys.argv) > 1 else "p4a.pt"
sys.argv = ["E.py", MODEL, "x", "1"]
exec(open("E.py").read().split("def job")[0])
from nic import ncols
from gold import seq
from Gget import ROI
import numba as nb, cv2
from stichoi.align import _refine

C = ncols()


@nb.njit(cache=True)
def al(r, g):
    """r: frames x 25 log ratios to the best class. g letters (24 = letter the editors could not read: any letter). free ends.
    returns score, and for each letter its first and last frame"""
    T = len(r)
    K = len(g)
    NEG = -1e9
    S = 2 * K - 1  # states: letter, blank, letter ...
    D = np.full((T, S), NEG)
    bk = np.zeros((T, S), np.int32)
    best = NEG
    bt = 0
    for t in range(T):
        for s in range(S):
            k = s // 2
            e = r[t, 24] if s % 2 else (r[t, g[k]] if g[k] < 24 else -0.7)
            m = NEG
            p = -1
            if s == 0:
                m = 0.0
                p = -2
            if t > 0:
                if D[t - 1, s] > m:
                    m = D[t - 1, s]
                    p = s
                if s > 0 and D[t - 1, s - 1] > m:
                    m = D[t - 1, s - 1]
                    p = s - 1
                if s > 1 and s % 2 == 0 and g[k] != g[k - 1] and D[t - 1, s - 2] > m:
                    m = D[t - 1, s - 2]
                    p = s - 2
            D[t, s] = m + e + (1.2 if (s % 2 == 0 and p != s) else 0)
            bk[t, s] = p
        if D[t, S - 1] > best:
            best = D[t, S - 1]
            bt = t
    F = np.full((K, 2), -1, np.int32)
    t = bt
    s = S - 1
    while True:
        if s % 2 == 0:
            k = s // 2
            if F[k, 1] < 0:
                F[k, 1] = t
            F[k, 0] = t
        p = bk[t, s]
        if p == -2 or t == 0:
            break
        s = p
        t -= 1
    return best, F


def place(seg, col, x, w, sc=0.25):
    f = f"jgp/{seg}_24.jpg"
    a, _ = page(f, False, sc)
    L = [seq(l) for l in C[col]]
    x0 = int(x * sc) - 60
    x1 = x0 + int(w * sc) + 120
    O = []
    for tr in tracks(a):
        ox, Y, s = strip(a, tr)
        s = s[:, : s.shape[1] // 4 * 4]
        with torch.no_grad():
            P = n(torch.tensor(s[None, None]))[:, 0].exp().numpy()
        i0 = max(0, (x0 - ox) // 4)
        i1 = min(len(P), (x1 - ox) // 4)
        if i1 - i0 < 40:
            continue
        lp = np.log(P[i0:i1] + 1e-6).astype(np.float64)
        r = lp - lp.max(1, keepdims=True)
        R = []
        for q, g in enumerate(L):
            while g and g[0] == 24:
                g = g[1:]
            while g and g[-1] == 24:
                g = g[:-1]
            if len(g) < 6:
                R.append((-9, None, g))
                continue
            v, F = al(r, np.array(g))
            R.append((v / len(g), F + i0, g))
        O.append((float(np.interp((x0 + x1) / 2, tr[0], tr[1])), R, ox, Y, P))
    O.sort(key=lambda z: z[0])
    # chain: line numbers rise down the page with the spacing of the page
    N = len(O)
    M = len(L)
    Z = np.array([[r[0] for r in o[1]] for o in O])
    base = np.median(Z[Z > -9])
    Z = Z - base - 0.25
    Z[Z < -3] = -9
    D = Z.copy()
    pv = -np.ones((N, M), int)
    for i in range(N):
        for m in range(M):
            for j in range(i):
                gap = (O[i][0] - O[j][0]) / (300 * sc)
                for q in range(max(0, m - 14), m):
                    if abs((m - q) - gap) <= max(0.8, 0.22 * gap) and D[j, q] + Z[i, m] > D[i, m]:
                        D[i, m] = D[j, q] + Z[i, m]
                        pv[i, m] = j * M + q
    i, m = np.unravel_index(D.argmax(), D.shape)
    ch = []
    while True:
        ch.append((i, m))
        p = pv[i, m]
        if p < 0:
            break
        i, m = p // M, p % M
    out = []
    for i, m in ch[::-1]:
        y, R, ox, Y, P = O[i]
        v, F, g = R[m]
        F = _refine(P, np.array(g), F)
        B = []
        for k, l in enumerate(g):
            c = (F[k, 0] + F[k, 1] + 1) / 2 * 4
            pr = P[F[k, 0] : F[k, 1] + 1, l].max() if l < 24 else 0
            B.append((l, (ox + c) / sc, float(Y[min(int(c), len(Y) - 1)]) / sc, float(pr)))
        out.append((m, round(v, 2), B))
    return out, N, M, len(ch)


if __name__ == "__main__":
    R = {}
    for k, (s, c, x, w) in ROI.items():
        o, N, M, _ = place(s, c, x, w)
        R[k] = o
        print(
            k,
            "col",
            c,
            "tracks",
            N,
            "edition lines",
            M,
            "placed",
            len(o),
            "letters",
            sum(len(b) for _, _, b in o),
            "read by picture",
            round(np.mean([q[3] > 0.4 for _, _, b in o for q in b if q[0] < 24]), 2),
            [(m, v) for m, v, _ in o],
            flush=True,
        )
    pickle.dump(R, open(f"G/place_{MODEL[:-3]}.pkl", "wb"))
