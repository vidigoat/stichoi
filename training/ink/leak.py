import re, urllib.request as u, numpy as np, cv2, pickle, csv
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree

B = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
nm = {m[1]: m[0] for m in re.findall(r"(((?:\d{14}))-w[\d-]+)/", open("sharp.txt").read())}
D = pickle.load(open("deep.pkl", "rb"))
RS = {r[0]: r for r in pickle.load(open("scan.pkl", "rb"))}
C = {}
for r in csv.DictReader(open("../../data/letters.csv")):
    if r["scroll"] == "PHercParis4" and r["scan_x"]:
        C.setdefault(int(r["column"]), []).append([float(r[k]) for k in ("scan_x", "scan_y", "scan_z")])
C = {k: np.array(v) for k, v in C.items()}


def get(d):
    s, fo, x, W, _ = d
    ks = sorted(
        set(
            re.findall(
                r"<Key>([^<]*tifxyz/x\.tif)", u.urlopen(B + f"?list-type=2&prefix=PHercParis4/segments/{nm[s]}/mesh/").read().decode()
            )
        )
    )
    k = [k for k in ks if "20260411134726" in k]
    if not k:
        return d, None, ks
    P = np.stack(
        [
            cv2.imdecode(np.frombuffer(u.urlopen(B + k[0].replace("/x.tif", f"/{c}.tif")).read(), np.uint8), cv2.IMREAD_UNCHANGED)
            for c in "xyz"
        ],
        -1,
    )
    H_, W_ = RS[s][1]
    n = P.shape[1]
    a, b = int(x / W_ * n), int((x + W) / W_ * n) + 1
    Q = P[:, a:b].reshape(-1, 3)
    return d, Q[(Q > 0).all(1)], (P.shape, k[0].split("/")[-2])


with ThreadPoolExecutor(8) as p:
    R = list(p.map(get, D))
print("voxel 2.4 um; nearest distance in mm from each column letter to each window")
K = [-13, -2, -5, -4, -3, -14, -15, -10, -1, -9]
print("window fold", *K, "| x y z ranges mm")
for (s, fo, x, W, _), Q, i in R:
    if Q is None:
        print(s, "no mesh", i)
        continue
    t = cKDTree(Q)
    print(
        s,
        fo,
        *[round(t.query(C[k])[0].min() * 0.0024, 2) if k in C else "na" for k in K],
        "|",
        i[0],
        *(np.stack([Q.min(0), Q.max(0)]) * 0.0024).round(1).T.tolist(),
    )
pickle.dump([(d, Q) for d, Q, _ in R], open("winxyz.pkl", "wb"))
