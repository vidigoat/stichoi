"""two label pictures per column at the ink picture's own grid: P = the public ink picture alone; T = the same, corrected by the placed text"""

import numpy as np, cv2, pickle
from Gget import ROI


def pic(seg):
    a = cv2.imread(f"jgp/{seg}_24.jpg", 0).astype(np.float32)
    h = a < 18
    a = np.clip((a - 36) / 199, 0, 1)
    a[h] = 0
    return a, h


S = 88


def crop(a, x, y, r=S):
    M = np.float32([[1, 0, r - x], [0, 1, r - y]])
    return cv2.warpAffine(a, M, (2 * r, 2 * r), flags=cv2.INTER_LINEAR)


def shift(c, t, m=20):
    """best shift of template t (2S) inside the larger crop c (2S+2m)"""
    r = cv2.matchTemplate(c.astype(np.float32), t.astype(np.float32), cv2.TM_CCORR)
    g = np.arange(-m, m + 1)
    r = r - r.max() * 0.0006 * (g[:, None] ** 2 + g[None] ** 2)
    i = np.unravel_index(r.argmax(), r.shape)
    return i[1] - m, i[0] - m


def shapes(pl, cols):
    """the scribe's own average shape of each letter, from places the picture reads well"""
    T = {}
    G = {l: [] for l in range(24)}
    for k in cols:
        a, _ = pic(ROI[k][0])
        for m, v, B in pl[k]:
            for i, (l, x, y, p) in enumerate(B):
                if l < 24 and p > 0.6:
                    lo = (B[i - 1][1] + x) / 2 if i else x - 60
                    hi = (B[i + 1][1] + x) / 2 if i + 1 < len(B) else x + 60
                    G[l].append((a, x, y, max(30, min(x - lo, 70)), max(30, min(hi - x, 70))))
    for l, g in G.items():
        if len(g) < 3:
            continue

        def cut(q, dx=0, dy=0, r=S):
            a, x, y, L, R = q
            c = crop(a, x + dx, y + dy, r)
            X = np.arange(-r, r) + dx
            return c * ((X > -L - 8) & (X < R + 8))[None]

        t = np.mean([cut(q) for q in g], 0)
        off = [(0, 0)] * len(g)
        for _ in range(4):
            tt = cv2.GaussianBlur(t, (0, 0), 3)
            off = [shift(cut(q, r=S + 20), tt) for q in g]
            m = np.mean(off, 0)
            t = np.mean([cut(q, o[0] - m[0], o[1] - m[1]) for q, o in zip(g, off)], 0)
        T[l] = (t, len(g))
    return T


def labels(k, pl, T):
    a, h = pic(ROI[k][0])
    H, W = a.shape
    P = np.full((H, W), 2, np.uint8)
    P[a > 0.55] = 1
    P[a < 0.3] = 0
    P[h] = 2
    Q = P.copy()
    n = [0, 0]
    box = np.zeros((H, W), np.uint8)
    for m, v, B in pl[k]:
        if v < -1.6:
            continue
        for i, (l, x, y, p) in enumerate(B):
            lo = (B[i - 1][1] + x) / 2 if i else x - 60
            hi = (B[i + 1][1] + x) / 2 if i + 1 < len(B) else x + 60
            lo = max(lo, x - 75)
            hi = min(hi, x + 75)
            x0, x1, y0, y1 = int(max(lo, 0)), int(min(hi, W)), int(max(y - 70, 0)), int(min(y + 70, H))
            box[y0:y1, x0:x1] = 1
            if l == 24 or l not in T:
                Q[y0:y1, x0:x1] = 2
                continue
            n[0] += 1
            if p > 0.4:
                continue
            n[1] += 1
            t = T[l][0] / max(T[l][0].max(), 1e-3)
            dx, dy = shift(crop(a, x, y, S + 20), t)
            M = np.float32([[1, 0, x + dx - S], [0, 1, y + dy - S]])
            w = cv2.warpAffine(t, M, (W, H))[y0:y1, x0:x1]
            q = P[y0:y1, x0:x1].copy()
            far = cv2.dilate((w > 0.28).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
            q[(q == 1) & far] = 2
            q[(q == 0) & (w > 0.28)] = 2
            q[(w > 0.6) & ~h[y0:y1, x0:x1]] = 1
            Q[y0:y1, x0:x1] = q
    return P, Q, box, n


if __name__ == "__main__":
    pl = pickle.load(open("G/place_p4a.pkl", "rb"))
    T = shapes(pl, ["t7", "t6", "t12", "t8"])
    pickle.dump(T, open("G/shapes.pkl", "wb"))
    A = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    print({A[l]: c for l, (t, c) in T.items()})
    cv2.imwrite(
        "shapes.png",
        np.vstack(
            [
                np.hstack([np.clip(T[l][0] if l in T else np.zeros((2 * S, 2 * S)), 0, 1) * 255 for l in r])
                for r in (range(0, 12), range(12, 24))
            ]
        )[::1, ::1],
    )
    out = {}
    for k in ROI:
        P, Q, box, n = labels(k, pl, T)
        out[k] = (P, Q, box)
        print(k, "letters", n[0], "given by the scribe shape", n[1], "pixels changed", int((P != Q).sum()))
    np.savez_compressed("G/labels.npz", **{f"{k}_{q}": v for k, o in out.items() for q, v in zip("PQB", o)})
    x = ROI["h13"][2]
    a, _ = pic(ROI["h13"][0])
    f = lambda z: cv2.resize(z[600:2200, x : x + 3200].astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    P, Q, _ = out["h13"]
    cv2.imwrite("labh13.png", np.vstack([f(a * 255), f(np.where(P == 2, 0.5, P) * 255), f(np.where(Q == 2, 0.5, Q) * 255)]))
