import numpy as np, sys, time, threading, http.client, ssl, os, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

B = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/segments/%s/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/%d/"


def shape(seg, lv):
    import json

    return json.loads(urllib.request.urlopen(B % (seg, lv) + ".zarray").read())["shape"]


def roi(seg, lv, y0, y1, x0, x1, z0, z1, bin=1, workers=48):
    """layers z0..z1 of a window; y,x in pixels of the level; bin averages neighbouring layers"""
    nz = (z1 - z0) // bin
    sh = shape(seg, lv)
    y0 = y0 // 128 * 128
    x0 = x0 // 128 * 128
    y1 = min(y1, sh[1])
    x1 = min(x1, sh[2])
    cy = range(y0 // 128, (y1 + 127) // 128)
    cx = range(x0 // 128, (x1 + 127) // 128)
    V = np.zeros((nz, len(cy) * 128, len(cx) * 128), np.uint8)
    u = B % (seg, lv)

    def g(c):
        i, j = c
        r = urllib.request.Request(u + f"0/{i}/{j}", headers={"Range": f"bytes={z0*16384}-{z1*16384-1}"})
        for k in range(6):
            try:
                d = urllib.request.urlopen(r, timeout=60).read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return 0
                time.sleep(1 + k)
            except Exception:
                time.sleep(1 + k)
        else:
            raise RuntimeError(c)
        a = np.frombuffer(d, np.uint8).reshape(z1 - z0, 128, 128)
        if bin > 1:
            a = a.reshape(nz, bin, 128, 128).mean(1).astype(np.uint8)
        V[:, (i - cy[0]) * 128 : (i - cy[0] + 1) * 128, (j - cx[0]) * 128 : (j - cx[0] + 1) * 128] = a
        return len(d)

    with ThreadPoolExecutor(workers) as p:
        n = sum(p.map(g, [(i, j) for i in cy for j in cx]))
    return V, y0, x0, n
