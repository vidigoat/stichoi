"""letters confirmed by the other scan: lines are followed on the 1.129 um picture, read there, and read again in a picture of the 2.4 um scan.
A letter counts when both readings give the same letter at the same place. Chance = the same with the lines of the 2.4 um picture swapped.
"""

import sys

READER = "open_b.pt"
sys.argv = ["E.py", READER, "x", "1"]
exec(open("E.py").read().split("def job")[0])
import cv2

SC = 0.25


def norm(f):
    a = cv2.imread(f, 0).astype(np.float32)
    h = a < 18
    a = np.clip((a - 36) / 199, 0, 1)
    a[h] = 0
    return a, h


def small4(a):
    return cv2.resize(a, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)


def peaks(P):
    a = P.argmax(1)
    o = []
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[j + 1] == a[i]:
            j += 1
        if a[i] < 24:
            o.append(((i + j) / 2, int(a[i]), float(P[i : j + 1, a[i]].max())))
        i = j + 1
    return o


def reads_on(a4, T):
    o = []
    for t in T:
        x0, Y, s = strip(a4, t)
        s = s[:, : s.shape[1] // 4 * 4]
        with torch.no_grad():
            o.append(n(torch.tensor(s[None, None].astype(np.float32)))[:, 0].exp().numpy())
    return o


def confirm(ref, test, pmin=0.5):
    """per line: letters read surely in ref, of these confirmed in test, and confirmed by a wrong line of test (mean over the other lines)"""
    out = []
    R = [[p for p in peaks(P) if p[2] > pmin] for P in ref]
    Q = [peaks(P) for P in test]
    hit = lambda r, q: sum(any(c == d and abs(t - u) <= 3 for u, d, _ in q) for t, c, _ in r)
    for i, r in enumerate(R):
        if len(r) < 4:
            continue
        w = [hit(r, q) for j, q in enumerate(Q) if j != i and len(test[j]) > 0.7 * len(ref[i])]
        out.append((len(r), hit(r, Q[i]), np.mean(w) if w else 0.0, len(Q[i])))
    return np.array(out).reshape(-1, 4)


def rate(q):
    return (q[:, 1].sum() - q[:, 2].sum()) / max(q[:, 0].sum(), 1)


def boot(Q, A, B, k=3000):
    r = np.random.default_rng(0)
    N = len(Q[A])
    d = []
    for _ in range(k):
        i = r.integers(0, N, N)
        d.append(rate(Q[B][i]) - rate(Q[A][i]))
    return rate(Q[B]) - rate(Q[A]), np.percentile(d, [2.5, 97.5])
