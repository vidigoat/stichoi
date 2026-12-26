"""ink picture of a column with one or more trained models: pr.py COL OUT.npy MODELS..."""

import sys, numpy as np, torch
from st import *

torch.set_flush_denormal(True)


def predict(k, ms, th=1):
    torch.set_num_threads(th)
    V = np.load(f"G/{k}.npy", mmap_mode="r")
    N = []
    for m in ms:
        n = Ink()
        n.load_state_dict(torch.load(m))
        N.append(n.eval())
    H, W = V.shape[1] // 2, V.shape[2] // 2
    O = np.zeros((H, W), np.float32)
    S = 512
    g = 32
    with torch.no_grad():
        for y in range(0, H, S - 2 * g):
            for x in range(0, W, S - 2 * g):
                a = np.zeros((16, 2 * S, 2 * S), np.float32)
                ys, xs = max(0, y - g), max(0, x - g)
                b = np.asarray(V[:, 2 * ys : 2 * ys + 2 * S, 2 * xs : 2 * xs + 2 * S])
                a[:, : b.shape[1], : b.shape[2]] = b
                if not b.any():
                    continue
                x_ = torch.tensor((a - 70) / 40)[None]
                with torch.autocast("cpu", torch.bfloat16):
                    q = [n(x_)[0].float().sigmoid() for n in N]
                p = sum(q).numpy() / len(N)
                yy, xx = min(H, y + S - 2 * g), min(W, x + S - 2 * g)
                O[y:yy, x:xx] = p[y - ys : yy - ys, x - xs : xx - xs]
    return O


if __name__ == "__main__":
    np.save(sys.argv[2], predict(sys.argv[1], sys.argv[3:], 2))
