"""test D2: letters of the edition on ten known columns, average of models 6A and 6B with the public picture"""

import sys, os

MS = sys.argv[1].split(",")
TAG = sys.argv[2]
sys.argv = ["ev.py", "open_b.pt", "-"]
exec(open("ev.py").read().split("if __name__=='__main__'")[0])
import pr
from multiprocessing import Pool

E = pickle.load(open("G/fresh.pkl", "rb"))
FR = {"f1": ("20231016151002", "P4 col -1", 1920), "f9": ("20231007101619", "P4 col -9", 8960)}


def job(k):
    torch.set_num_threads(1)
    f = f"G/o{TAG}_{k}.npy"
    if not os.path.exists(f):
        np.save(f, pr.predict(k, MS, 1))
    o = np.load(f)
    if k in FR:
        sg, c, x0 = FR[k]
        a, _ = pic(sg)
        s = np.zeros_like(a)
        h = min(a.shape[0], o.shape[0])
        w = min(a.shape[1] - x0, o.shape[1])
        s[:h, x0 : x0 + w] = o[:h, :w]
        L = []
        for m, B in E[(sg, c)].items():
            x = np.array([b[2] for b in B]) * sc
            y = np.array([b[3] for b in B]) * sc
            X = np.arange(int(x[0]) - 12, int(x[-1]) + 13).astype(np.float32)
            L.append((m, [b[1] for b in B], X, np.interp(X, x, y).astype(np.float32)))
    else:
        a, L = lines_of(k)
        s = full(k, o, a.shape)
    return k, {z: score(p, L) for z, p in (("public", a), ("small", s), ("average", (a + s) / 2))}


if __name__ == "__main__":
    R = {"public": [], "small": [], "average": []}
    with Pool(4) as p:
        for k, c in p.imap(job, ["h13", "e2", "h5", "h4", "h3", "e14", "e15", "e10", "f1", "f9"], 1):
            for z in R:
                R[z].append(c[z])
            print(k, {z: (int(q[:, 2].sum()), int(q[:, 0].sum())) for z, q in c.items()}, flush=True)
    A = {z: np.concatenate(q) for z, q in R.items()}
    r = np.random.default_rng(0)
    p = A["public"]
    N = len(p)
    for z, q in A.items():
        d = [(q[i, 2].sum() - p[i, 2].sum()) / p[i, 0].sum() for i in (r.integers(0, N, N) for _ in range(5000))]
        print(
            z,
            "right",
            round(q[:, 2].sum() / q[:, 0].sum(), 3),
            "error",
            round(q[:, 1].sum() / q[:, 0].sum(), 3),
            "minus public",
            round((q[:, 2].sum() - p[:, 2].sum()) / p[:, 0].sum(), 3),
            np.round(np.percentile(d, [2.5, 97.5]), 3),
            "lines",
            N,
        )
