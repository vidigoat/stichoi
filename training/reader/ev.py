"""letters read right on a held-out column, from any ink picture, by a frozen reader: ev.py READER COL PICS.npy..."""

import sys

ARGS = sys.argv[1:]
sys.argv = ["E.py", ARGS[0], "x", "1"]
exec(open("E.py").read().split("def job")[0])
from Gget import ROI
from lab import pic
from train import ed, dec
import cv2

sc = 0.25


def lines_of(k):
    a, _ = pic(ROI[k][0])
    a4 = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    pl = pickle.load(open("G/place_open_b.pkl", "rb"))[k]
    out = []
    for m, v, B in pl:
        if v < -2:
            continue
        x = np.array([b[1] for b in B]) * sc
        y = np.array([b[2] for b in B]) * sc
        x, i = np.unique(x, return_index=True)
        y = y[i]
        X = np.arange(int(x[0]) - 12, int(x[-1]) + 13).astype(np.float32)
        Y = np.interp(X, x, y).astype(np.float32)
        out.append((m, [b[0] for b in B], X, Y))
    return a, out


def rd(a, X, Y):
    a4 = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    mx = np.tile(X, (H, 1))
    my = Y[None] + np.arange(H, dtype=np.float32)[:, None] - 27
    s = cv2.remap(a4, mx, my, cv2.INTER_LINEAR)
    w = (s.shape[1] + 3) // 4 * 4
    s = np.pad(s, ((0, 0), (0, w - s.shape[1])))
    with torch.no_grad():
        return n(torch.tensor(s[None, None].astype(np.float32)))[:, 0]


def sub(g, h):
    """letters right: longest common subsequence, letters the editors doubt left out; and wrong or extra letters read"""
    D = np.zeros((len(g) + 1, len(h) + 1), int)
    for i in range(len(g)):
        for j in range(len(h)):
            D[i + 1, j + 1] = max(D[i, j + 1], D[i + 1, j], D[i, j] + (g[i] == h[j]))
    return D[-1, -1]


def score(a, L):
    R = []
    for m, g, X, Y in L:
        lp = rd(a, X, Y)
        h = [int(q) for q in dec(lp)]
        k = [q for q in g if q < 24]
        R.append((len(k), ed(h, k), sub(k, h), len(h)))
    return np.array(R)


def full(k, O, shape):
    seg, c, x, w = ROI[k]
    x0 = max(0, x - 200) * 2 // 128 * 128 // 2
    A = np.zeros(shape, np.float32)
    h = min(shape[0], O.shape[0])
    w = min(O.shape[1], shape[1] - x0)
    A[:h, x0 : x0 + w] = O[:h, :w]
    return A


if __name__ == "__main__":
    k = ARGS[1]
    a, L = lines_of(k)
    f = lambda s: f"letters {s[:,0].sum()} right {s[:,2].sum()/s[:,0].sum():.3f} error {s[:,1].sum()/s[:,0].sum():.3f} read {s[:,3].sum()}"
    print(k, "public picture", f(score(a, L)))
    for p in ARGS[2:]:
        print(k, p, f(score(full(k, np.load(p), a.shape), L)))
