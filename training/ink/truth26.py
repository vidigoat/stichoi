"""letters of the edition placed on the 2026 surfaces by scan position (volume 20260411134726)"""

import re, csv, pickle, numpy as np, collections

src = open("leak2.py").read()
exec(src[: src.index("src=open('leak.py').read(); exec(src[src.index('C={}')")])
RS = {r[0]: r for r in pickle.load(open("scan.pkl", "rb"))}
A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
R = [r for r in csv.DictReader(open("../../data/letters.csv")) if r["scroll"] == "PHercParis4" and r["scan_x"]]
P = np.array([[float(r[k]) for k in ("scan_x", "scan_y", "scan_z")] for r in R])
out = {}
for s in sorted(nm)[:3]:
    M = mesh(nm[s])
    H_, W_ = RS[s][1]
    ok = (M > 0).all(2)
    yy, xx = np.nonzero(ok)
    d, i = cKDTree(M[ok]).query(P, distance_upper_bound=0.12 / 0.0024)
    L = collections.defaultdict(list)
    for r, q, j in zip(R, d, i):
        if np.isfinite(q):
            L[(int(r["column"]), int(r["line"]))].append(
                (
                    int(r["letter_in_line"]),
                    A.index(r["letter"]) if r["letter"] in A else 24,
                    (xx[j] + 0.5) / M.shape[1] * W_,
                    (yy[j] + 0.5) / M.shape[0] * H_,
                    float(r["seen"] or 0),
                )
            )
    K = {}
    D = collections.Counter()
    for k, v in L.items():
        v.sort()
        D["all"] += len(v)
        if len(v) < 5:
            D["short"] += len(v)
            continue
        y = np.array([b[3] for b in v])
        x = np.array([b[2] for b in v])
        n = np.array([b[0] for b in v])
        g = np.abs(y - np.median(y)) < 90
        m = np.median(
            [(x[j] - x[i]) / (n[j] - n[i]) for i in range(len(v)) for j in range(i + 1, len(v)) if n[j] > n[i] and g[i] and g[j]] or [0]
        )
        if not 120 < m < 330:
            D["slope"] += len(v)
            D["pr"] += 1
            D["pr"] < 4 and print(k, round(m), [(b[0], int(b[2]), int(b[3])) for b in v])
            continue
        c = np.median((x - m * n)[g])
        g &= np.abs(x - m * n - c) < 600
        best = [None] * len(v)
        for i in range(len(v)):
            if g[i]:
                p = [best[j] for j in range(i) if best[j] and x[j] + 15 < x[i]]
                best[i] = (max(p, key=len) if p else []) + [i]
        q = max([b_ for b_ in best if b_] or [[]], key=len)
        D["dropped"] += len(v) - len(q)
        if len(q) >= 5:
            K[k] = [v[i] for i in q]
    print(dict(D))
    out[s] = K
    c = collections.Counter()
    [c.update({k[0]: len(v)}) for k, v in K.items()]
    print(nm[s], dict(c), "lines", len(K))
    print(
        {
            c_: (
                int(min(b[2] for k, v in K.items() if k[0] == c_ for b in v)),
                int(max(b[2] for k, v in K.items() if k[0] == c_ for b in v)),
            )
            for c_ in c
        }
    )
pickle.dump(out, open("truth26.pkl", "wb"))
