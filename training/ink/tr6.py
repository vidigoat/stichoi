"""train a small ink model. ARM P or T; COLS comma list; SEED; STEPS; THREADS; OUT"""

import sys, time, pickle, numpy as np, torch
from st import *
from lab import pic
import cv2, glob

cv2.setNumThreads(1)
from Gget import ROI

ARM, COLS, SEED, STEPS, TH, OUT = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
FOLD = sys.argv[9]
torch.set_num_threads(TH)
torch.set_flush_denormal(True)
torch.manual_seed(SEED)
r = np.random.default_rng(SEED)
Z = np.load("G/labels.npz")
pl = pickle.load(open("G/place_p4a.pkl", "rb"))
N = 256
M = N // 2
D = {}
for k in COLS:
    V = np.load(f"G/{k}.c.npy", mmap_mode="r")
    y0, x0 = pickle.load(open(f"G/{k}.c.pkl", "rb"))
    h, w = V.shape[0] // 2, V.shape[1] // 2
    a_, ho = pic(ROI[k][0])
    f_ = glob.glob(f"j11/{ROI[k][0]}*")
    if f_:
        b_ = cv2.resize(
            np.clip((cv2.imread(f_[0], 0).astype(np.float32) - 36) / 199, 0, 1), (a_.shape[1], a_.shape[0]), interpolation=cv2.INTER_AREA
        )
        a_ = np.maximum(a_, b_)
    a_[ho] = -1
    L = a_[y0 : y0 + h, x0 : x0 + w].copy()
    h = min(h, L.shape[0])
    w = min(w, L.shape[1])
    D[k] = (V, L, [(y - y0, x - x0) for m, v, B in pl[k] if v >= -1.6 for l, x, y, p in B], h, w)


def norm(f):
    a = cv2.imread(f, 0).astype(np.float32)
    h = a < 18
    a = np.clip((a - 36) / 199, 0, 1)
    a[h] = 0
    return a, h


RS = {r[0]: r for r in pickle.load(open("scan.pkl", "rb"))}
for sg, fo, x, W_, _n in pickle.load(open("deep.pkl", "rb")):
    if fo != FOLD:
        continue
    H_, WW = RS[sg][1]
    a_, ho = norm(f"js/{sg}.jpg")
    ho = cv2.resize(ho.astype(np.float32), (WW, H_), interpolation=cv2.INTER_AREA) > 0.2
    a_ = cv2.resize(a_, (WW, H_), interpolation=cv2.INTER_AREA)
    a_[ho] = -1
    V = np.load(f"G/d_{sg}.npy", mmap_mode="r")
    h = min(H_, V.shape[0] // 2)
    C = [(q[1], q[0] - x) for q in RS[sg][5] if x <= q[0] < x + W_]
    D[sg] = (V, a_[:h, x : x + W_].copy(), C, h, W_)
    COLS = COLS + [sg]
K = [k for k in COLS for _ in range(1)]
W = np.array([len(D[k][2]) for k in K], float)
W[:] = [1 / 8 if k in RS else 1 / 16 for k in K]
W /= W.sum()
print(len(K), "places", flush=True)


def patch():
    while 1:
        k = K[r.choice(len(K), p=W)]
        V, L, C, h, w = D[k]
        if r.random() < 0.75:
            y, x = C[r.integers(len(C))]
            y += r.integers(-70, 71)
            x += r.integers(-60, 61)
        else:
            x = r.integers(M // 2, w - M // 2)
            ys = [c[0] for c in C]
            y = r.integers(int(min(ys)), int(max(ys)))
        y = int(np.clip(y - M // 2, 0, h - M))
        x = int(np.clip(x - M // 2, 0, w - M))
        a = np.moveaxis(np.asarray(V[2 * y : 2 * y + N, 2 * x : 2 * x + N]), -1, 0).astype(np.float32)
        l = L[y : y + M, x : x + M]
        if (a == 0).mean() > 0.4:
            continue
        if r.random() < 0.5:
            a = a[:, ::-1]
            l = l[::-1]
        if r.random() < 0.5:
            a = a[:, :, ::-1]
            l = l[:, ::-1]
        s = r.integers(-1, 2)
        a = np.roll(a, s, 0) if s else a
        return (a - 70) / 40 * r.uniform(0.85, 1.15) + r.normal(0, 0.1), l


if __name__ == "__main__":
    n = Ink().to(memory_format=torch.channels_last)
    LR = float(sys.argv[8]) if len(sys.argv) > 8 else 3e-3
    if len(sys.argv) > 7:
        n.load_state_dict(torch.load(sys.argv[7]))
    op = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=2e-2)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, LR, STEPS, pct_start=0.1)
    t = time.time()
    run = None
    for i in range(STEPS):
        B = [patch() for _ in range(16)]
        x = torch.tensor(np.stack([b[0] for b in B]).copy()).to(memory_format=torch.channels_last)
        y = torch.tensor(np.stack([b[1] for b in B]).copy())
        with torch.autocast("cpu", torch.bfloat16):
            o = n(x)
        o = o.float()
        m = (y >= 0).float()
        g = y.clamp(0, 1)
        p = o.sigmoid()
        s = (
            (F.binary_cross_entropy_with_logits(o, g, reduction="none") * m).sum() / m.sum()
            + 1
            - (2 * (p * g * m).sum() + 1) / ((p * m).sum() + (g * m).sum() + 1)
        )
        op.zero_grad()
        s.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 3)
        op.step()
        sc.step()
        run = s.item() if run is None else 0.97 * run + 0.03 * s.item()
        if i % 500 == 499:
            torch.save(n.state_dict(), OUT)
        if i % 50 == 49:
            print(i + 1, round(run, 3), round(time.time() - t), flush=True)
    torch.save(n.state_dict(), OUT)
