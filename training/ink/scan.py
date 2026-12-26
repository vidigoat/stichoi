"""where does the 1.129 um picture alone show the most surely read letters? (2.4 um pictures are not looked at)"""

from ag import *
import glob, sys, pickle
from multiprocessing import Pool


def job(f):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    s = f[3:17]
    p = cv2.imread(f"jp4/{s}.jpg", 0)
    H_, W_ = p.shape
    a, _ = norm(f)
    a = cv2.resize(a, (W_, H_), interpolation=cv2.INTER_AREA)
    a4 = small4(a)
    T = tracks(a4)
    R = reads_on(a4, T)
    L = []
    for t, P in zip(T, R):
        x0 = max(0, t[0][0] - 120)
        for q in peaks(P):
            if q[2] > 0.5:
                X = x0 + q[0] * 4
                L.append((X * 4, float(np.interp(X, t[0], t[1])) * 4, q[1], q[2]))
    L = np.array(L).reshape(-1, 4)
    W = 2800
    b = max([(int(((L[:, 0] >= x) & (L[:, 0] < x + W)).sum()), x) for x in range(0, max(1, W_ - W), 100)] or [(0, 0)])
    return s, (H_, W_), cv2.imread(f, 0).shape, len(L), b, L


if __name__ == "__main__":
    torch.set_num_threads(1)
    with Pool(4) as p:
        R = p.map(job, sorted(glob.glob("js/*.jpg")), 1)
    pickle.dump(R, open("scan.pkl", "wb"))
    for r in R:
        print(*r[:5])
