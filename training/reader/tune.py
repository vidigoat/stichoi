# teach a reader on scroll lines mixed with made-up lines. Nothing here comes from an older reader.
import torch, numpy as np, pickle, time, cv2, sys
from net import Net
import synth
from ftune import D, L, aug, labels, cer
from torch.utils.data import DataLoader, IterableDataset

UN = (15, 16, 18, 19)  # columns with whole lines: their labels need no reader


class DD(IterableDataset):
    def __init__(s, lab, p4, mix):
        s.a = (lab, p4, mix)

    def __iter__(s):
        lab, p4, (k4, k1, ks) = s.a
        synth.PF = synth.BG
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        r = np.random.default_rng([torch.utils.data.get_worker_info().id, 5])
        K = k4 + k1 + ks
        while 1:
            X = []
            Y = []
            for _ in range(k4):
                c, st, h = p4[r.integers(len(p4))]
                X.append(aug(r, st))
                Y.append(h)
            for _ in range(k1):
                c, p, k, h = lab[r.integers(len(lab))]
                X.append(aug(r, D[(c, p, ["2.4", "2.4t"][r.integers(2)])][1][k]))
                Y.append(h)
            for _ in range(ks):
                a, b = synth.line(r)
                X.append(a)
                Y.append(b)
            W = (max(x.shape[1] for x in X) + 7) // 4 * 4
            T = np.zeros((K, 1, 56, W), np.float32)
            for j, x in enumerate(X):
                T[j, 0, :, : x.shape[1]] = x
            yield torch.tensor(T), torch.tensor([int(z) for y in Y for z in y]), torch.tensor([len(y) for y in Y])


def tune(src, out, lab, p4, mix, N, lr=1.5e-3):
    torch.manual_seed(1)
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    n = Net()
    n.load_state_dict(torch.load(src))
    op = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=2e-2)
    sc = torch.optim.lr_scheduler.OneCycleLR(op, lr, N, pct_start=0.05)
    dl = iter(DataLoader(DD(lab, p4, mix), batch_size=None, num_workers=2, prefetch_factor=6))
    n.train()
    t = time.time()
    run = None
    for i in range(N):
        x, y, l = next(dl)
        o = n(x)
        s = (L(o, y, torch.full((len(l),), o.shape[0]), l) / l).mean()
        if not torch.isfinite(s):
            print("skipped a batch")
            continue
        op.zero_grad()
        s.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 5)
        op.step()
        sc.step()
        run = s.item() if run is None else 0.98 * run + 0.02 * s.item()
        if i % 100 == 99:
            print(out, i + 1, round(run, 3), round(time.time() - t), flush=True)
            torch.save(n.state_dict(), out)
    torch.save(n.state_dict(), out)
    return n.eval()


def stage1(src="fonts_only.pt", N1=700, N2=1600):
    n = Net()
    n.load_state_dict(torch.load(src))
    n.eval()
    lab = [x for x in labels(n) if x[0] in UN]
    print("whole lines", len(lab), "error before", round(cer(n, lab, UN)[0], 3), flush=True)
    m = tune(src, "s1.pt", lab, None, (0, 10, 14), N1)
    la = labels(m)
    print("all 1667 lines", len(la), flush=True)
    pickle.dump(la, open("lab_open.pkl", "wb"))
    tune(src, "m1667.pt", la, None, (0, 10, 14), N2)


def stage2(src, p4f, out, N):
    tune(src, out, pickle.load(open("lab_open.pkl", "rb")), pickle.load(open(p4f, "rb")), (9, 5, 10), N, 1.2e-3)


if __name__ == "__main__":
    if sys.argv[1] == "1":
        stage1()
    else:
        stage2(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
