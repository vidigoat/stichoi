import cv2, numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d as g1, uniform_filter1d as u1

H = 56


def page(f, flip=False, scale=0.25):
    a = cv2.imread(f, 0)
    a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    if flip:
        a = a[:, ::-1]
    hole = a < 18
    a = np.clip((a - 36) / 199, 0, 1)
    a[hole] = 0
    return a, ~hole


SL = np.linspace(-0.18, 0.18, 19)


def tracks(a, step=60, win=240, minlen=4, mind=48):
    """follow rows of writing; the local slope of the rows is measured first, so tilted columns are followed too"""
    h, w = a.shape
    b0 = np.minimum(cv2.GaussianBlur(a, (0, 0), 1.5), 0.8)
    xs = np.arange(win // 2, w - win // 2, step)
    BB = []
    SS = []
    nb = 12
    bw = win // nb
    for x in xs:
        c = b0[:, x - win // 2 : x + win // 2].reshape(h, nb, bw).mean(2)
        best = None
        Q = []
        for s in SL:
            r = np.zeros(h)
            for k in range(nb):
                r += np.roll(c[:, k], -int(round(s * (k - (nb - 1) / 2) * bw)))
            r /= nb
            r = r / (0.03 + np.sqrt(np.maximum(u1(r, 181), 0)))
            b = u1(r, 25) - u1(r, 75)
            Q.append(b)
        Q = np.array(Q)
        E = u1(np.maximum(Q, 0) ** 2, 301, axis=1)
        BB.append(Q)
        SS.append(E)
    SS = np.array(SS)
    SS = u1(SS, 5, axis=0)
    K = SS.argmax(1)
    act = []
    done = []
    for i, x in enumerate(xs):
        k = K[i]
        b = g1(BB[i][k, np.arange(h)], 2)
        pk, _ = find_peaks(b, distance=mind, prominence=0.02)
        used = set()
        na = []
        for t in act:
            y0 = t[1][-1]
            yi = int(np.clip(y0, 0, h - 1))
            y = y0 + SL[k[yi]] * step
            c = [(abs(p - y), p) for p in pk if p not in used and abs(p - y) < 15]
            if c:
                p = min(c)[1]
                used.add(p)
                t[0].append(x)
                t[1].append(0.35 * y + 0.65 * p)
                t[2] = 0
                na.append(t)
            else:
                t[2] += 1
                if t[2] > 3:
                    done.append(t)
                else:
                    t[0].append(x)
                    t[1].append(y)
                    na.append(t)
        for p in pk:
            if p not in used and all(abs(p - t[1][-1]) > 28 for t in na):
                na.append([[x], [float(p)], 0])
        act = na
    done += act
    return [(np.array(t[0]), g1(np.array(t[1]), 1.2)) for t in done if len(t[0]) >= minlen]


def strip(a, tr, win=240):
    x0 = max(0, tr[0][0] - win // 2)
    x1 = min(a.shape[1], tr[0][-1] + win // 2)
    X = np.arange(x0, x1).astype(np.float32)
    Y = np.interp(X, tr[0], tr[1]).astype(np.float32)
    mx = np.tile(X, (H, 1))
    my = Y[None] + np.arange(H, dtype=np.float32)[:, None] - 27
    return x0, Y, cv2.remap(a, mx, my, cv2.INTER_LINEAR)


if __name__ == "__main__":
    import sys

    a, m = page("jp4/20260623171400.jpg", True)
    T = tracks(a)
    print(a.shape, len(T))
    v = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for t in T:
        cv2.polylines(v, [np.stack(t, 1).astype(np.int32)], False, (0, 0, 255), 3)
    cv2.imwrite("ln.png", cv2.resize(v[:, :3000], None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
