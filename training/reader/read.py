import torch, numpy as np, pickle
from net import Net
from synth import BG

AL = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"


def post(n, strips):
    """average frame posteriors over several pictures of the same line (same width)"""
    n.eval()
    o = 0
    with torch.no_grad():
        for s in strips:
            w = (s.shape[1] + 7) // 4 * 4
            x = np.zeros((56, w), np.float32)
            x[:, : s.shape[1]] = s
            for g in (1.0, 0.75):
                o = o + n(torch.tensor(np.clip(x * g, 0, 1))[None, None])[:, 0].exp().numpy()
    return o / (2 * len(strips))


def lattice(P, temp=0.7, eps=0.015):
    """frames -> list of rows (25 log-odds), inserting neutral rows where a gap is wide"""
    a = P.argmax(1)
    pk = []
    i = 0
    T = len(a)
    nb = 1 - P[:, 24]
    while i < T:
        if a[i] != 24:
            j = i
            while j + 1 < T and a[j + 1] == a[i]:
                j += 1
            pk.append((np.average(np.arange(i, j + 1), weights=nb[i : j + 1]), P[i : j + 1, :24].sum(0)))
            i = j + 1
        else:
            i += 1
    if len(pk) < 2:
        return [], ""
    x = np.array([p[0] for p in pk])
    d = np.diff(x)
    pit = np.median(d)
    pit = min(max(pit, 6), 15)
    R = []
    t = ""
    for k, (c, q) in enumerate(pk):
        if k:
            g = int(round((x[k] - x[k - 1]) / pit)) - 1
            for _ in range(min(g, 12)):
                R.append(np.zeros(25))
                t += "."
        q = q / q.sum()
        q = (1 - eps * 24) * q + eps
        r = np.zeros(25)
        r[:24] = temp * np.log(q / BG)
        r[24] = -1.5
        R.append(r)
        t += AL[q.argmax()]
    return R, t


def segs(R, m=9):
    if not R:
        return []
    k = max(1, round(len(R) / m))
    return [np.array(x) for x in np.array_split(np.array(R), k)]
