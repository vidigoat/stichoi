import sys

sys.argv = ["ev.py", sys.argv[1], "-"]
import os

exec(open("ev.py").read().split("if __name__=='__main__'")[0])
import pr

F = {"h13": "A", "e2": "A", "h5": "B", "h4": "B", "h3": "B", "e14": "C", "e15": "C", "e10": "C"}
R = {"public": [], "small": [], "average": []}
for k, f in F.items():
    a, L = lines_of(k)
    o = f"G/o4_{k}.npy"
    if not os.path.exists(o):
        np.save(o, pr.predict(k, [f"G/4{f}.pt"], 4))
    s = full(k, np.load(o), a.shape)
    for z, p in (("public", a), ("small", s), ("average", (a + s) / 2)):
        R[z].append(score(p, L))
    print(k, {z: round(float(q[-1][:, 2].sum() / q[-1][:, 0].sum()), 3) for z, q in R.items()}, flush=True)
A = {z: np.concatenate(q) for z, q in R.items()}
r = np.random.default_rng(0)
N = len(A["public"])
for z, q in A.items():
    p = A["public"]
    d = [(q[i, 2].sum() - p[i, 2].sum()) / p[i, 0].sum() for i in (r.integers(0, N, N) for _ in range(5000))]
    print(
        z,
        "right",
        round(q[:, 2].sum() / q[:, 0].sum(), 3),
        "error",
        round(q[:, 1].sum() / q[:, 0].sum(), 3),
        "minus public",
        round((q[:, 2].sum() - p[:, 2].sum()) / p[:, 0].sum(), 3),
        "95%",
        np.round(np.percentile(d, [2.5, 97.5]), 3),
    )
