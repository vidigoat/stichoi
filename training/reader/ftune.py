import torch, numpy as np, pickle, sys
from net import Net
import synth
from train import ed, dec
from read import *
from gold import cols, seq

D = pickle.load(open("strips.pkl", "rb"))
C = cols()
torch.set_num_threads(4)
L = torch.nn.CTCLoss(blank=24, reduction="none", zero_infinity=False)


def nll(n, s, g):
    w = (s.shape[1] + 7) // 4 * 4
    x = np.zeros((56, w), np.float32)
    x[:, : s.shape[1]] = s
    with torch.no_grad():
        o = n(torch.tensor(x)[None, None])
    return [L(o, torch.tensor(h), torch.tensor([o.shape[0]]), torch.tensor([len(h)])).item() if len(h) else 1e9 for h in g]


def labels(n):
    """gold label per strip; column pieces cut by a picture edge get the best-fitting prefix/suffix"""
    out = []
    n.eval()
    for (c, p, v), (l0, ss) in D.items():
        if v != "2.4":
            continue
        for i, s in enumerate(ss):
            if l0 - 1 + i >= len(C[c]):
                continue
            g = seq(C[c][l0 - 1 + i])
            if c in (15, 16, 18, 19):
                if 24 in g:
                    continue
                h = g
            else:
                pre = p in ("0",) or (p == "a" and c in (13, 14, 20))
                cand = [g[:k] for k in range(3, len(g) + 1)] if pre else [g[k:] for k in range(0, len(g) - 3)]
                cand = [h for h in cand if 24 not in h]
                if not cand:
                    continue
                q = nll(n, s, cand)
                q = [a / (len(h) + 4) for a, h in zip(q, cand)]
                h = cand[int(np.argmin(q))]
            out.append((c, p, i, h))
    return out


def aug(r, s):
    s = s.copy()
    sc = r.uniform(0.85, 1.15)
    w = int(s.shape[1] * r.uniform(0.88, 1.12))
    M = cv2.getRotationMatrix2D((s.shape[1] / 2, 28), r.uniform(-1, 1), 1)
    M[1, 2] += r.uniform(-4, 4)
    s = cv2.warpAffine(s, M, (s.shape[1], 56))
    s = cv2.resize(s, (w, 56))
    s = np.clip(s * r.uniform(0.6, 1.3) + r.normal(0, 0.03, s.shape), 0, 1)
    for _ in range(r.integers(0, 4)):
        x = r.integers(0, w - 6)
        s[:, x : x + r.integers(3, 12)] *= r.uniform(0, 0.6)
    return s.astype(np.float32)


import cv2


def ft(test, lab, steps=250, seed=0):
    n = Net()
    n.load_state_dict(torch.load("base.pt"))
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr = [x for x in lab if x[0] not in test]
    op = torch.optim.AdamW(n.parameters(), 5e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps)
    n.train()
    for k in range(steps):
        X = []
        Y = []
        for _ in range(12):
            c, p, i, h = tr[r.integers(len(tr))]
            X.append(aug(r, D[(c, p, ["2.4", "2.4t"][r.integers(2)])][1][i]))
            Y.append(h)
        for _ in range(8):
            a, b = synth.line(r)
            X.append(a)
            Y.append(b)
        W = max(x.shape[1] for x in X)
        W = (W + 7) // 4 * 4
        T = np.zeros((20, 1, 56, W), np.float32)
        for j, x in enumerate(X):
            T[j, 0, :, : x.shape[1]] = x
        o = n(torch.tensor(T))
        s = (
            L(o, torch.tensor(sum([list(y) for y in Y], [])), torch.full((20,), o.shape[0]), torch.tensor([len(y) for y in Y]))
            / torch.tensor([len(y) for y in Y])
        ).mean()
        op.zero_grad()
        s.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 5)
        op.step()
        sch.step()
    return n


def cer(n, lab, test):
    e = c = 0
    for co, p, i, h in lab:
        if co in test:
            P = post(n, [D[(co, p, v)][1][i] for v in ("2.4", "2.4t")])
            e += ed([int(x) for x in dec(torch.tensor(P))], h)
            c += len(h)
    return e / c, c
