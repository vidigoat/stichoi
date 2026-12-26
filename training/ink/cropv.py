import numpy as np, pickle, os
from Gget import ROI

pl = pickle.load(open("G/place_p4a.pkl", "rb"))
s = 0
for k in ROI:
    V = np.load(f"G/{k}.npy", mmap_mode="r")
    x0 = max(0, ROI[k][2] - 200) * 2 // 128 * 128 // 2
    C = np.array([(b[2], b[1] - x0) for m, v, B in pl[k] if v >= -1.6 for b in B])
    y0, x0_ = np.maximum(C.min(0) - 130, 0).astype(int)
    y1, x1 = (C.max(0) + 130).astype(int)
    y1 = min(y1, V.shape[1] // 2)
    x1 = min(x1, V.shape[2] // 2)
    a = np.array(V[:, 2 * y0 : 2 * y1, 2 * x0_ : 2 * x1])
    np.save(f"G/{k}.c.npy", a)
    pickle.dump((y0, x0 + x0_), open(f"G/{k}.c.pkl", "wb"))
    s += a.nbytes
    print(k, a.shape, y0, x0 + x0_, round(s / 1e9, 2))
