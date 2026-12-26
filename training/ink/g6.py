import sys, os

sys.argv = ["ev.py", "open_b.pt", "-"]
exec(open("ev.py").read().split("if __name__=='__main__'")[0])
import pr

E = pickle.load(open("G/fresh.pkl", "rb"))
R = {"public": [], "small": [], "average": []}
for k, (sg, c), x0 in (("f1", ("20231016151002", "P4 col -1"), 1920), ("f9", ("20231007101619", "P4 col -9"), 8960)):
    a, _ = pic(sg)
    f = f"G/o6_{k}.npy"
    if not os.path.exists(f):
        np.save(f, pr.predict(k, ["G/4A.pt", "G/4B.pt", "G/4C.pt"], 2))
    o = np.load(f)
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
    for z, p in (("public", a), ("small", s), ("average", (a + s) / 2)):
        R[z].append(score(p, L))
    print(k, c, {z: (int(q[-1][:, 2].sum()), int(q[-1][:, 0].sum())) for z, q in R.items()}, flush=True)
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
