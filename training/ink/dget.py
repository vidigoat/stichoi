import pickle, re, dlv, numpy as np, os, time

nm = {m[1]: m[0] for m in re.findall(r"(((?:\d{14}))-w[\d-]+)/", open("sharp.txt").read())}
for s, f, x, W, n in pickle.load(open("deep.pkl", "rb")):
    o = f"G/d_{s}.npy"
    if os.path.exists(o):
        continue
    t = time.time()
    sh = dlv.shape(nm[s], 2)
    g = 0
    Y = []
    out = np.lib.format.open_memmap(o + ".part", "w+", np.uint8, (sh[1], 2 * W, 16))
    for y in range(0, sh[1], 1024):
        V, vy, vx, b = dlv.roi(nm[s], 2, y, min(y + 1024, sh[1]), 2 * x, 2 * (x + W), 24, 88, 4)
        g += b
        h = min(1024, sh[1] - y)
        out[y : y + h] = np.moveaxis(V[:, :h, 2 * x - vx : 2 * x - vx + 2 * W], 0, -1)
    out.flush()
    del out
    os.rename(o + ".part", o)
    print(s, sh, g / 1e9, round(time.time() - t), flush=True)
