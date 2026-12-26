import numpy as np


def mask(F, W=200, H=100, k=5):
    a = F[:-1].astype(np.int64)
    b = F[1:].astype(np.int64)
    ok = (a < 24) & (b < 24)
    C = np.bincount(a[ok] * 24 + b[ok], minlength=576).reshape(24, 24) + 1.0
    L = np.log(C / C.sum(1, keepdims=True))
    v = np.zeros(len(a), np.float32)
    v[ok] = L[a[ok], b[ok]]
    cs = np.concatenate([[0], np.cumsum(v, dtype=np.float64)])
    cn = np.concatenate([[0], np.cumsum(ok)])
    s = np.arange(0, len(a) - W, H)
    n = cn[s + W] - cn[s]
    m = np.where(n >= 50, (cs[s + W] - cs[s]) / np.maximum(n, 1), np.nan)
    med = np.nanmedian(m)
    sd = 1.4826 * np.nanmedian(abs(m - med))
    bad = np.where(m < med - k * sd)[0]
    O = F.copy()
    for i in bad:
        O[s[i] : s[i] + W] = 24
    print("median", round(med, 3), "sd", round(sd, 3), "windows blanked", len(bad), "letters", int((O != F).sum()), flush=True)
    return O
