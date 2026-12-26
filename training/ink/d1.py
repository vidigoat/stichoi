"""test D1: agreement with the 1.129 um scan on windows whose fold model never saw them. d1.py old|new"""

import sys

ARM = sys.argv[1]
from ag import *
import pickle, os
from st import Ink
from multiprocessing import Pool

RS = {r[0]: r for r in pickle.load(open("scan.pkl", "rb"))}


def pred(V, ms):
    N = []
    for m in ms:
        q = Ink()
        q.load_state_dict(torch.load(m))
        N.append(q.eval())
    Hh, Ww = V.shape[0] // 2, V.shape[1] // 2
    O = np.zeros((Hh, Ww), np.float32)
    S = 512
    g = 32
    with torch.no_grad():
        for y in range(0, Hh, S - 2 * g):
            for x in range(0, Ww, S - 2 * g):
                a = np.zeros((2 * S, 2 * S, 16), np.float32)
                ys, xs = max(0, y - g), max(0, x - g)
                b = np.asarray(V[2 * ys : 2 * ys + 2 * S, 2 * xs : 2 * xs + 2 * S])
                a[: b.shape[0], : b.shape[1]] = b
                if not b.any():
                    continue
                z = torch.tensor(np.moveaxis((a - 70) / 40, -1, 0).copy())[None]
                with torch.autocast("cpu", torch.bfloat16):
                    p = sum(q(z)[0].float().sigmoid() for q in N).numpy() / len(N)
                yy, xx = min(Hh, y + S - 2 * g), min(Ww, x + S - 2 * g)
                O[y:yy, x:xx] = p[y - ys : yy - ys, x - xs : xx - xs]
    return O


def job(d):
    s, fo, x, W, _ = d
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    H_, W_ = RS[s][1]
    o = f"G/p{ARM}_{s}.npy"
    if not os.path.exists(o):
        np.save(o, pred(np.load(f"G/d_{s}.npy", mmap_mode="r"), [f"G/6{fo}.pt"] if ARM == "new" else ["G/4B.pt"]))
    sm = np.load(o)
    a, h = norm(f"jp4/{s}.jpg")
    f = cv2.resize(norm(f"js/{s}.jpg")[0], (W_, H_), interpolation=cv2.INTER_AREA)
    k = min(H_, sm.shape[0])
    a, h, f, sm = a[:k, x : x + W], h[:k, x : x + W], f[:k, x : x + W], sm[:k].copy()
    sm[h] = 0
    f4 = small4(f)
    T = tracks(f4)
    R = reads_on(f4, T)
    return s, fo, {z: confirm(R, reads_on(small4(p), T)) for z, p in (("public", a), ("small", sm), ("average", (a + sm) / 2))}


if __name__ == "__main__":
    torch.set_num_threads(1)
    D = pickle.load(open("deep.pkl", "rb"))
    Q = {z: [] for z in ("public", "small", "average")}
    with Pool(4) as p:
        for s, fo, c in p.imap(job, D, 1):
            print(s, fo, "letters", int(c["public"][:, 0].sum()), {z: round(float(rate(q)), 3) for z, q in c.items()}, flush=True)
            for z in Q:
                Q[z].append(c[z])
    up = sum(rate(a) > rate(b) for a, b in zip(Q["average"], Q["public"]))
    Q = {z: np.concatenate(q) for z, q in Q.items()}
    for z, q in Q.items():
        print(
            ARM,
            z,
            "letters",
            int(q[:, 0].sum()),
            "confirmed",
            round(q[:, 1].sum() / q[:, 0].sum(), 3),
            "chance",
            round(q[:, 2].sum() / q[:, 0].sum(), 3),
            "net",
            round(rate(q), 3),
            "letters read per line",
            round(q[:, 3].mean(), 1),
        )
    for z in ("small", "average"):
        print(ARM, z, "minus public", *boot(Q, "public", z), "lines", len(Q["public"]), "windows up", up)
