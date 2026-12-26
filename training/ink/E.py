import sys, torch, pickle, glob, time, json
from net import Net
from read import lattice, segs
from lines import *
import small

torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
torch.set_flush_denormal(True)
n = Net()
n.load_state_dict(torch.load(sys.argv[1]))
n.eval()


def reads(f, flip, scale=0.25):
    a, m = page(f, flip, scale)
    out = []
    for t in tracks(a):
        x0, Y, s = strip(a, t)
        w = s.shape[1] // 4 * 4
        with torch.no_grad():
            P = n(torch.tensor(s[None, None, :, :w]))[:, 0].exp().numpy()
        out.append((x0, Y, P))
    return a.shape, out


def queries(shape, out, W=400, step=60, pitch=80):
    for x in range(0, shape[1] - W // 2, step):
        L = []
        for x0, Y, P in out:
            i0 = (x - x0) // 4
            i1 = i0 + W // 4
            j0, j1 = max(0, i0), min(len(P), i1)
            if j1 - j0 < W // 8:
                continue
            c = min(max(x + W // 2 - x0, 0), len(Y) - 1)
            L.append((Y[c], P[j0:j1]))
        L.sort(key=lambda z: z[0])
        S = []
        G = []
        ys = []
        last = None
        for y, P in L:
            R, t = lattice(P)
            if sum(1 for r in R if r.any()) < 4:
                continue
            g = 0 if last is None else max(0, round((y - last) / pitch) - 1) * 17
            last = y
            for k, s in enumerate(segs(R)):
                S.append(s)
                G.append(min(g, 60) if k == 0 else 0)
                ys.append(y)
        if len(S) > 4:
            yield x, S, G, ys


def job(f, combos=((False, 0.25), (False, 0.3), (True, 0.25)), widths=(2300, 3200)):
    for fl, sc in combos:
        t = time.time()
        sh, o = reads(f, fl, sc)
        H = []
        c = []
        for w in widths:
            for x, S, G, ys in queries(sh, o, int(w * sc), int(400 * sc), PITCH * sc):
                a, b = small.best(S, G)
                c.append(float(b[0]))
                H.append((round(float(a[0]), 1), small.name(a[1]), int(x / sc), int(ys[a[2]] / sc), w))
        H.sort(reverse=True)
        th = np.mean(c) + 5 * np.std(c) if c else 0
        k = {}
        for h in H:
            k.setdefault(h[1], h)
        print(
            __import__("re").search(r"20\d{12}", f.split("/")[-1]).group(),
            "mirrored" if fl else "as is",
            sc,
            len(H),
            "chance max",
            round(max(c or [0]), 1),
            round(time.time() - t),
            "s",
            list(k.values())[:4],
            flush=True,
        )


PITCH = 300
if __name__ == "__main__":
    fs = (
        sys.argv[2].split(",")
        if "/" in sys.argv[2]
        else [f"jp4/{i}.jpg" for i in sys.argv[2].split(",")] if sys.argv[2] != "all" else sorted(glob.glob("jp4/*.jpg"), reverse=True)
    )
    torch.set_num_threads(1)
    import cv2

    cv2.setNumThreads(1)
    from multiprocessing import Pool

    with Pool(4) as p:
        for _ in p.imap_unordered(job, fs, 1):
            pass
