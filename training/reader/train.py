# reader from random weights, on made-up lines only. usage: train.py STEPS OUT
import torch, numpy as np, time, sys, cv2, pickle
from net import Net
import synth
from torch.utils.data import IterableDataset, DataLoader


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a):
        q = [i + 1]
        for j, y in enumerate(b):
            q.append(min(q[-1] + 1, p[j + 1] + 1, p[j] + (x != y)))
        p = q
    return p[-1]


def dec(o):
    a = o.argmax(-1).tolist()
    return [c for i, c in enumerate(a) if c != 24 and (i == 0 or a[i - 1] != c)]


class D(IterableDataset):
    def __iter__(s):
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        i = torch.utils.data.get_worker_info()
        r = np.random.default_rng([i.id if i else 0, 77])
        while 1:
            B = [synth.line(r) for _ in range(24)]
            yield torch.tensor(np.stack([b[0] for b in B]))[:, None], torch.tensor([int(c) for b in B for c in b[1]]), torch.tensor(
                [len(b[1]) for b in B]
            )


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    n = Net()
    N = int(sys.argv[1])
    from gold import cols, seq

    S = pickle.load(open("strips.pkl", "rb"))
    C = cols()
    V = [
        (S[(c, "a", "2.4")][1][k], [z for z in seq(C[c][S[(c, "a", "2.4")][0] - 1 + k]) if z != 24])
        for c in (15, 16, 18, 19)
        for k in range(len(S[(c, "a", "2.4")][1]))
        if S[(c, "a", "2.4")][0] - 1 + k < len(C[c])
    ]

    def real():  # letter error on whole PHerc. 1667 lines, watched only, never trained on here
        n.eval()
        e = c = 0
        with torch.no_grad():
            for s, g in V:
                w = s.shape[1] // 4 * 4
                e += ed(dec(n(torch.tensor(s[None, None, :, :w]))[:, 0]), g)
                c += len(g)
        n.train()
        return e / c

    dl = iter(DataLoader(D(), batch_size=None, num_workers=2, prefetch_factor=6))
    op = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-2)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, N, pct_start=0.1)
    L = torch.nn.CTCLoss(blank=24, zero_infinity=True)
    t = time.time()
    run = None
    E = K = 0
    for i in range(N):
        x, y, l = next(dl)
        o = n(x)
        s = L(o, y, torch.full((len(l),), o.shape[0]), l)
        op.zero_grad()
        s.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 5)
        op.step()
        sc.step()
        run = s.item() if run is None else 0.98 * run + 0.02 * s.item()
        if i % 50 == 49:
            k = 0
            for j in range(len(l)):
                g = y[k : k + l[j]].tolist()
                k += l[j]
                E += ed(dec(o[:, j]), g)
                K += len(g)
        if i % (100 if i < 500 else 500) == 99 + (400 if i >= 500 else 0):
            print(
                i + 1,
                "loss",
                round(run, 3),
                "made-up error",
                round(E / K, 3),
                "scroll 1667 error",
                round(real(), 3),
                round(time.time() - t),
                "s",
                flush=True,
            )
            E = K = 0
            torch.save(n.state_dict(), sys.argv[2])
