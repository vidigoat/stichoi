import cv2, glob, numpy as np, pickle

# column boxes and approximate line rows, found on the picture by layout only. units: px of a (1/6) reduced picture
w18 = 1.0215
w23 = 1.066
SP = {
    (17, "a"): ("20240304144031", 12, 432, [58, 108, 170, 230, 290, 350, 405, 462, 520, 572, 623], 1, w18),
    (18, "a"): ("20240304144031", 515, 1070, [60, 112, 170, 232, 290, 350, 405, 460, 518, 572, 620], 2, w18),
    (19, "a"): ("20240304144031", 1130, 1685, [62, 115, 178, 235, 293, 352, 407, 465, 522, 572, 612], 2, w18),
    (20, "a"): ("20240304144031", 1750, 1992, [75, 127, 185, 243, 302, 358, 415, 472, 526, 576], 2, w18),
    (20, "b"): ("20240304141531", 5, 412, [75, 130, 188, 247, 310, 368, 428, 484, 540, 595], 2, 1),
    (14, "b"): ("20240304161941", 15, 490, [158, 212, 268, 325, 380, 430, 480, 530, 585], 2, w23),
    (15, "a"): ("20240304161941", 585, 1090, [42, 92, 145, 188, 240, 300, 352, 408, 465, 520, 572], 1, w23),
    (16, "a"): ("20240304161941", 1185, 1670, [42, 95, 150, 212, 265, 325, 383, 437, 490, 538, 580], 1, w23),
    (17, "0"): ("20240304161941", 1765, 1995, [45, 97, 152, 212, 268, 325, 382, 437, 493, 545, 593], 1, w23),
    (14, "a"): ("20251208130119", 553, 752, [45, 115, 182, 250, 325, 398, 462, 525, 590, 655], 1, 5 / 6),
    (13, "b"): ("20251208130119", 5, 400, [60, 125, 187, 265, 330, 400, 470, 530, 600, 655], 1, 5 / 6),
    (13, "a"): ("20251212185248", 1183 - 775, 1557 - 775, [65, 130, 195, 268, 335, 410, 485, 545, 605, 665], 1, 5 / 6),
}
VOL = {
    "2.4": "2.399um*volume-20251217075048-2026",
    "2.4t": "2.399um*volume-20251217075048-t2",
    "1.1": "1.129um*L1-2026",
    "1.1t": "1.129um*L1-t2",
}


def load(seg, v):
    return cv2.imread(glob.glob(f"j1667/PHerc1667-{seg}-{VOL[v]}*")[0], 0)


H = 56


def get(seg, v, x0, x1, ys, m, ref):
    im = load(seg, v)
    s = im.shape[1] / ref[1]
    sy = im.shape[0] / ref[0]
    im = cv2.resize(im, (int(ref[1] / 4), int(ref[0] / 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo = 36.0
    hole = im < 18
    im = np.clip((im - lo) / (235 - lo), 0, 1)
    im[hole] = 0
    q = m * 6 / 4
    X0, X1 = max(0, int(x0 * q)), int(x1 * q)
    out = []
    # follow the baseline: shift each fifth of the line by up to 7 px to centre the ink band
    for y in ys:
        yc = y * q
        C = im[max(0, int(yc) - 60) : int(yc) + 60, X0:X1]
        off = max(0, 60 - int(yc))
        w = C.shape[1]
        prof = []
        best = None
        for sl in np.linspace(-0.04, 0.04, 9):
            r = np.zeros(120)
            for k in range(8):
                seg_ = C[:, k * w // 8 : (k + 1) * w // 8].sum(1)
                sh = int(round(sl * (k - 3.5) * w / 8))
                t = np.zeros(120)
                t[off : off + len(seg_)] = seg_
                r += np.roll(t, -sh)
            r = np.convolve(r, np.ones(26), "same")
            c = 50 + np.argmax(r[50:71])
            if best is None or r[c] > best[0]:
                best = (r[c], sl, c)
        _, sl, c = best
        M = np.float32([[1, 0, 0], [sl, 1, off + 0 - (c - 27) - sl * w / 2]])
        out.append(cv2.warpAffine(C, M, (w, H)))
    return out


if __name__ == "__main__":
    D = {}
    for (col, p), (seg, x0, x1, ys, l0, m) in SP.items():
        ref = load(seg, "2.4").shape
        for v in VOL:
            D[(col, p, v)] = (l0, get(seg, v, x0, x1, ys, m, ref))
    pickle.dump(D, open("strips.pkl", "wb"))

    def sheet(ks):
        W = max(s.shape[1] for k in ks for s in D[k][1])
        R = []
        for k in ks:
            for s in D[k][1]:
                R.append(np.pad(s, ((0, 2), (0, W - s.shape[1])), constant_values=0.5))
        return np.vstack(R) * 255

    cv2.imwrite("s18.png", np.hstack([np.pad(sheet([(18, "a", v)]), ((0, 0), (0, 10))) for v in ("2.4", "1.1")]).astype(np.uint8))
