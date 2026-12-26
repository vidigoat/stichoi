import pickle, numpy as np, re, cv2, csv, urllib.request as u
from scipy.spatial import cKDTree

src = open("leak.py").read()
exec(src[: src.index("D=pickle")])


def mesh(seg):
    ks = sorted(
        set(
            re.findall(r"<Key>([^<]*tifxyz/x\.tif)", u.urlopen(B + f"?list-type=2&prefix=PHercParis4/segments/{seg}/mesh/").read().decode())
        )
    )
    k = [k for k in ks if "20260411134726" in k][0]
    return np.stack(
        [
            cv2.imdecode(np.frombuffer(u.urlopen(B + k.replace("/x.tif", f"/{c}.tif")).read(), np.uint8), cv2.IMREAD_UNCHANGED)
            for c in "xyz"
        ],
        -1,
    )


src = open("leak.py").read()
exec(src[src.index("C={}") : src.index("def get")])
# column -15 and -10: from the 2023 meshes, pixels of the stored column area
from Gget import ROI


def area(k):
    sg, c, x, w = ROI[k]
    P = mesh(sg)
    a = cv2.imread(f"jgp/{sg}_24.jpg", 0)
    n = P.shape[1]
    Q = P[::4, int(x / a.shape[1] * n) : int((x + w) / a.shape[1] * n) : 4].reshape(-1, 3)
    return Q[(Q > 0).all(1)]


try:
    for k in ("e15", "e10"):
        C[ROI[k][1]] = area(k)
except Exception as e:
    print("area", k, repr(e))
print("control: whole surfaces that should hold the columns, nearest / median distance mm")
for s in sorted(nm)[:3]:
    Q = mesh(nm[s]).reshape(-1, 3)
    Q = Q[(Q > 0).all(1)]
    t = cKDTree(Q)
    print(nm[s], {k: (round(d.min() * 0.0024, 3), round(float(np.median(d)) * 0.0024, 3)) for k in C for d in [t.query(C[k])[0]]})
print("training/test windows: nearest mm, number of points nearer than 0.1 mm")
for d, Q in pickle.load(open("winxyz.pkl", "rb"))[:5]:
    t = cKDTree(Q)
    print(
        d[0],
        {
            k: (round(q.min() * 0.0024, 2), int((q < 0.1 / 0.0024).sum()))
            for k in C
            if k in (-13, -2, -5, -4, -3, -14, -15, -10, -1, -9)
            for q in [t.query(C[k])[0]]
        },
    )
