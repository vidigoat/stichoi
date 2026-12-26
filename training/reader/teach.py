import sys

M, OUT = sys.argv[1:3]
sys.argv = ["E.py", M, "x", "4"]
exec(open("E.py").read().split("def job")[0])
import pickle, cv2
from nic import ncols
from gold import seq

C = ncols()


def align(P, g):
    """place the letters g on frames; free start and end. returns gain over 'nothing here', start, end"""
    lp = np.log(P + 1e-6)
    T = len(P)
    bl = lp[:, 24]
    K = len(g)
    NEG = -1e9
    # score relative to local best path so that a bad line cannot win
    fr = lp.max(1)
    r = lp - fr[:, None]
    B = np.full(K, NEG)
    BB = np.full(K, NEG)
    sB = np.zeros(K, int)
    sBB = np.zeros(K, int)
    best = (NEG, 0, 0)
    for t in range(T):
        nB = np.full(K, NEG)
        nBB = np.full(K, NEG)
        a = np.zeros(K, int)
        b = np.zeros(K, int)
        for k in range(K):
            c = [(B[k], sB[k])]
            if k == 0:
                c.append((0.0, t))
            else:
                c.append((BB[k - 1], sBB[k - 1]))
                if g[k] != g[k - 1]:
                    c.append((B[k - 1], sB[k - 1]))
            m = max(c)
            nB[k] = m[0] + r[t, g[k]] + (1.2 if m[1] == t or m[0] != B[k] else 0)
            a[k] = m[1]
            m = max((B[k], sB[k]), (BB[k], sBB[k]))
            nBB[k] = m[0] + r[t, 24]
            b[k] = m[1]
        B, BB, sB, sBB = nB, nBB, a, b
        if B[K - 1] > best[0]:
            best = (B[K - 1], sB[K - 1], t + 1)
    return best


def harvest(page, col, x, w, sc=0.25):
    f = f"jp4/{page}_24.jpg"
    sh, o = reads(f, False, sc)
    a, _ = page_(f, sc)
    L = [seq(l) for l in C[col]]
    x0 = int(x * sc) - 60
    x1 = x0 + int(w * sc) + 120
    out = []
    for tr, (ox, Y, P) in zip(tracks(a), o):
        i0 = max(0, (x0 - ox) // 4)
        i1 = min(len(P), (x1 - ox) // 4)
        if i1 - i0 < 40:
            continue
        R = []
        for n_, g in enumerate(L):
            if len(g) < 8 or 24 in g:
                # longest certain run of a damaged line
                h = []
                q = []
                for z in g + [24]:
                    if z == 24:
                        if len(q) > len(h):
                            h = q
                        q = []
                    else:
                        q.append(z)
                g = h
                if len(g) < 8:
                    continue
            s, b, e = align(P[i0:i1], g)
            R.append((s / len(g), n_, b + i0, e + i0, g))
        if len(R) < 3:
            continue
        R.sort(reverse=True, key=lambda z: z[0])
        yc = float(np.interp((x0 + x1) / 2, tr[0], tr[1]))
        out.append((yc, R[0][1], round(R[0][0], 2), round(R[0][0] - R[1][0], 2), tr, ox, R[0][2], R[0][3], R[0][4]))
    out.sort(key=lambda z: z[0])
    return a, out


def page_(f, sc):
    return page(f, False, sc)


if __name__ == "__main__":
    DS = []
    for pg, col, x, w in (
        ("20231012184424", -6, 6000, 3200),
        ("20231012184424", -7, 1600, 3200),
        ("20231005123336", -12, 6400, 3200),
        ("20231210121321", -8, 1600, 3200),
    ):
        a, o = harvest(pg, col, x, w)
        # keep lines whose edition number rises down the page: longest consistent chain
        n_ = len(o)
        bs = [max(0.0, z[3]) + 0.05 for z in o]
        pv = [-1] * n_
        for i in range(n_):
            for j in range(i):
                gap = (o[i][0] - o[j][0]) / 80
                if o[j][1] < o[i][1] and abs((o[i][1] - o[j][1]) - gap) <= max(1, 0.35 * gap):
                    v = bs[j] + max(0, o[i][3]) + 0.05
                    if v > bs[i]:
                        bs[i] = v
                        pv[i] = j
        i = int(np.argmax(bs))
        ch = []
        while i >= 0:
            ch.append(o[i])
            i = pv[i]
        ch = ch[::-1]
        print(pg, col, "strips", n_, "kept", [(z[1] + 1, z[2], z[3]) for z in ch])
        for z in ch:
            _, _, st = strip(a, z[4])
            b = max(0, z[6] * 4 - 14)
            e = min(st.shape[1], z[7] * 4 + 14)
            DS.append((col, st[:, b:e], [int(q) for q in z[8]]))
    pickle.dump(DS, open(OUT, "wb"))
    print(len(DS), "lines", sum(len(d[2]) for d in DS), "letters")
    W = max(d[1].shape[1] for d in DS)
    cv2.imwrite("p4l.png", np.vstack([np.pad(d[1], ((0, 2), (0, W - d[1].shape[1])), constant_values=0.4) for d in DS[:30]]) * 255)
    A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    for d in DS[:30]:
        print(d[0], "".join(A[q] for q in d[2]))
