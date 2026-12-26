# Lines of random Greek letters for training: half drawn from our own stroke descriptions (hand.py), half from free fonts (fonts.py), bent and roughened.
import pickle, numpy as np, cv2
from hand import Hand

AL = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"
BG = np.array(
    [
        0.108,
        0.006,
        0.016,
        0.024,
        0.10,
        0.003,
        0.036,
        0.012,
        0.095,
        0.037,
        0.03,
        0.032,
        0.09,
        0.004,
        0.105,
        0.037,
        0.037,
        0.08,
        0.08,
        0.048,
        0.008,
        0.009,
        0.002,
        0.031,
    ]
)
BG /= BG.sum()
PF = 0.5 * BG + 0.5 / 24 * 1.0
PF /= PF.sum()  # rare letters are shown more often than they occur
G = pickle.load(open("fontglyphs.pkl", "rb"))
FAM = {}
for i, g in enumerate(G):
    FAM.setdefault(g[0], []).append(i)
FN = sorted(FAM)
H = 56


def warp(r, im, amp, cell):
    h, w = im.shape
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    dx = cv2.resize(r.normal(0, amp, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(r.normal(0, amp, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(im, X + dx, Y + dy, cv2.INTER_LINEAR)


class Font:
    def __init__(s, r):
        s.r = r
        f = FAM[FN[r.integers(len(FN))]]
        _, s.H, s.g = G[f[r.integers(len(f))]]
        s.h = r.uniform(24, 36)
        s.sx = r.uniform(0.8, 1.45)
        s.sl = r.normal(0, 0.08)
        s.v = {c: r.integers(9) for c in range(24)}
        s.b = r.uniform(0.5, 2.2)

    def letter(s, c):
        r = s.r
        o = s.g[c]
        a = o[s.v[c] % len(o)].astype(np.float32) / 255
        k = s.h / s.H * r.uniform(0.9, 1.1)
        body = a.shape[0]
        # the small-letter omega is low; bring it to body height
        if AL[c] == "Ω" and a.shape[0] < 0.85 * s.H:
            k *= s.H / a.shape[0] * r.uniform(0.8, 1)
        w, h = max(2, int(a.shape[1] * k * s.sx * r.uniform(0.88, 1.12))), max(4, int(a.shape[0] * k))
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        ex = max(0, h - s.h * 1.05)  # letters taller than the rest hang below the line
        p = 6
        a = np.pad(a, p)
        rot = r.normal(0, 4)
        M = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), rot, 1)
        M[0, 1] += s.sl
        M[0, 2] -= s.sl * a.shape[0] / 2
        a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]))
        a = warp(r, a, s.b, 12)
        xs = np.where(a.max(0) > 0.3)[0]
        a = a[:, xs[0] : xs[-1] + 1] if len(xs) else a
        return a, p, h - ex * (0.6 if AL[c] in "ΡΦΨ" else 0)  # picture, top row of the letter, its height down to the baseline


def write(r, S, n=None, W=640, x=None, base=None):
    im = np.zeros((H, W), np.float32)
    x = r.integers(0, 30) if x is None else x
    t = []
    sp = r.uniform(0, 20) if r.random() < 0.8 else r.uniform(-3, 3)
    base = r.uniform(37, 46) if base is None else base
    sl = r.uniform(-0.015, 0.015)
    wob = r.uniform(0.3, 1.8)
    while 1:
        c = int(r.choice(24, p=PF))
        g, o, h = S.letter(c)
        w = g.shape[1]
        if x + w >= W - 4:
            break
        y = int(round(base + sl * x - h - o + r.normal(0, wob)))
        a = max(0, -y)
        b = min(g.shape[0], H - y)
        if b > a:
            im[y + a : y + b, x : x + w] = np.maximum(im[y + a : y + b, x : x + w], g[a:b])
        t.append(c)
        x = max(0, x + w + max(-3, int(sp + r.normal(0, 2))))
        if r.random() < 0.04:
            x += int(r.integers(8, 45))
        if n and len(t) >= n:
            break
    return im, t


def rough(r, im):
    W = im.shape[1]
    k = int(r.integers(1, 6))
    if k > 1:
        im = cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) if r.random() < 0.5 else np.ones((k, k), np.uint8))
    if r.random() < 0.6:
        im = warp(r, im, r.uniform(0.3, 1.6), int(r.integers(8, 40)))
    lo = cv2.resize(
        r.random((H // (q := int(r.integers(5, 16))) + 2, W // q + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC
    )
    im = im * (lo > r.uniform(0, 0.5))  # broken strokes
    if r.random() < 0.25:
        a = int(r.integers(0, W - 60))
        b = a + int(r.integers(10, 60))
        im[:, a:b] *= r.uniform(0, 0.6)  # a faded stretch
    im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), r.uniform(0.7, 2.4))
    n = cv2.GaussianBlur((r.random((H, W)) < r.uniform(0, 0.022)).astype(np.float32), (0, 0), r.uniform(0.8, 2.0)) * r.uniform(4, 10)
    if r.random() < 0.35:
        cx, cy = r.integers(W), r.integers(H)
        yy, xx = np.mgrid[:H, :W]
        m = np.exp(-(((xx - cx) / 60) ** 2) - ((yy - cy) / 25) ** 2)
        n += cv2.GaussianBlur((r.random((H, W)) < 0.08 * m).astype(np.float32), (0, 0), 1.3) * 7
    im = np.clip(im * r.uniform(1, 2.5), 0, 1) + n * 0.6
    if r.random() < 0.5:
        im = 1 / (1 + np.exp(-(im - 0.45) * r.uniform(8, 20))) * 1.0  # ink pictures are nearly black and white
    return np.clip(im * r.uniform(0.75, 1) + r.normal(0, 0.03, im.shape), 0, 1).astype(np.float32)


def line(r, n=None, W=640):
    S = Hand(r) if r.random() < 0.55 else Font(r)
    im, t = write(r, S, n, W)
    if r.random() < 0.35:  # feet or heads of the neighbouring line
        o, _ = write(r, S, None, W, base=(r.uniform(4, 10) if r.random() < 0.5 else r.uniform(80, 92)))
        im = np.maximum(im, o)
    return rough(r, im), t


if __name__ == "__main__":
    import time

    r = np.random.default_rng(3)
    t = time.time()
    X = [line(r) for _ in range(100)]
    print("ms per line", (time.time() - t) * 10, len(FN))
    cv2.imwrite("syn.png", (np.vstack([x[0] for x in X[:16]]) * 255).astype(np.uint8))
