"""The organisers' 3D ink map v12A of PHerc. Paris. 4, drawn on a flattened surface: at each pixel the brightest value within 38 um of the surface.
The map is read from the web in blocks and not kept."""
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from .sharpen import BLACK, WHITE, _get

WEB = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MAP = WEB + "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/2/"
SCAN, STEP = "20260411134726", 8                                        # the 2.4 um scan; a voxel of the map is 8 of its voxels, 19.2 um
SIDE, KEPT, TILE, REACH = 256, 90, 512, 2                               # block side; blocks held in memory (1.5 GB); pixels done at a time; voxels to each side


def surface(segment):
    """Scan positions (x, y, z) of the surface's nodes, from the organisers' tifxyz on the 2.4 um scan."""
    import tifffile
    with urllib.request.urlopen(f"{WEB}?list-type=2&prefix=PHercParis4/segments/{segment}/mesh/", timeout=60) as r:
        found = [k for k in set(re.findall(r"<Key>([^<]*tifxyz/x\.tif)", r.read().decode())) if SCAN in k]
    if not found:
        raise ValueError(f"{segment}: the organisers have no surface of it on the 2.4 um scan")
    x = min(found, key=len)
    return np.stack([tifffile.imread(io.BytesIO(_get(WEB + x[:-5] + c + ".tif"))) for c in "xyz"], -1).astype(np.float32)


@nb.njit(parallel=True)
def _places(y0, x0, h, w, height, width, nodes):
    """Map positions (z, y, x) of a tile's pixels; pixel to node as in vc_render_tifxyz."""
    gh, gw = nodes.shape[:2]
    out = np.full((h, w, 3), np.nan, np.float32)
    for a in nb.prange(h):
        gy = (y0 + a - .5 * (height - 1)) * gh / height + gh / 2
        i = int(np.floor(gy))
        if i < 0 or i >= gh - 1:
            continue
        for b in range(w):
            gx = (x0 + b - .5 * (width - 1)) * gw / width + gw / 2
            j = int(np.floor(gx))
            if j < 0 or j >= gw - 1 or min(nodes[i, j, 2], nodes[i + 1, j, 2], nodes[i, j + 1, 2], nodes[i + 1, j + 1, 2]) <= 0:
                continue
            f, g = gy - i, gx - j
            for c in range(3):
                q = (nodes[i, j, c] * (1 - g) + nodes[i, j + 1, c] * g) * (1 - f) + (nodes[i + 1, j, c] * (1 - g) + nodes[i + 1, j + 1, c] * g) * f
                out[a, b, 2 - c] = (q + .5) / STEP - .5
    return out


@nb.njit(parallel=True)
def _normals(p, top):
    """Unit normals inside the tile's margin of one pixel, and the blocks that will be touched."""
    h, w = p.shape[0] - 2, p.shape[1] - 2
    out, touched = np.zeros((h, w, 3), np.float32), np.zeros((h, top[0] // SIDE + 1, top[1] // SIDE + 1, top[2] // SIDE + 1), np.bool_)
    for a in nb.prange(h):
        for b in range(w):
            u, v = p[a + 1, b + 2] - p[a + 1, b], p[a + 2, b + 1] - p[a, b + 1]
            n = np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], np.float32)
            size = np.sqrt((n * n).sum())
            if not size > 0 or np.isnan(p[a + 1, b + 1, 0]):
                out[a, b, 0] = np.nan
                continue
            out[a, b] = n / size
            for e in range(-REACH, REACH + 1):
                q = p[a + 1, b + 1] + out[a, b] * e
                for corner in range(8):
                    i = [min(max(int(q[d]) + (corner >> d & 1), 0), top[d]) // SIDE for d in range(3)]
                    touched[a, i[0], i[1], i[2]] = True
    return out, touched


@nb.njit(parallel=True)
def _brightest(p, normals, top, where, blocks):
    h, w = normals.shape[:2]
    out = np.zeros((h, w), np.uint8)
    for a in nb.prange(h):
        for b in range(w):
            if np.isnan(normals[a, b, 0]):
                continue
            best = 0.
            for e in range(-REACH, REACH + 1):
                z, y, x = [min(max(p[a + 1, b + 1, d] + normals[a, b, d] * e, 0.), top[d] - .1) for d in range(3)]
                i, j, k = int(z), int(y), int(x)
                f, g, q, v = z - i, y - j, x - k, 0.
                for c in range(8):
                    l, m, n = i + (c >> 2), j + (c >> 1 & 1), k + (c & 1)
                    s = where[l // SIDE, m // SIDE, n // SIDE]
                    if s >= 0:
                        v += blocks[s, l % SIDE, m % SIDE, n % SIDE] * (f if c >> 2 else 1 - f) * (g if c >> 1 & 1 else 1 - g) * (q if c & 1 else 1 - q)
                best = max(best, v)
            out[a, b] = BLACK + int(best * (WHITE - BLACK) / 255 + .5)
    return out


def picture(segment, shape, x0=0, x1=None, log=print):
    """The map on the surface, on the grid and in the grey values of the organisers' ds8 picture, whose (height, width) is `shape`. 0 where there is no surface."""
    from numcodecs import Blosc
    nodes, (height, width) = surface(segment), shape
    if abs(shape[0] / nodes.shape[0] / (shape[1] / nodes.shape[1]) - 1) > .01:
        raise ValueError(f"{segment}: the picture does not have the proportions of the surface")
    size = json.loads(_get(MAP + ".zarray"))["shape"]
    top, unpack = np.array(size) - 1, Blosc()
    out, blocks, where = np.zeros(shape, np.uint8), np.zeros((KEPT, SIDE, SIDE, SIDE), np.uint8), np.full([-(-s // SIDE) for s in size], -1, np.int32)
    held, used, rows = [None] * KEPT, np.zeros(KEPT, int), range(0, height, TILE)

    def load(job):
        d = _get(MAP + "/".join(map(str, job[0])))
        blocks[job[1]] = 0 if d is None else np.frombuffer(unpack.decode(d), np.uint8).reshape(SIDE, SIDE, SIDE)
    with ThreadPoolExecutor(32) as pool:
        for n, y in enumerate(rows):
            for x in [x for x in range(0, width, TILE) if x + TILE > x0 and x < (x1 or width)][::-1 if n % 2 else 1]:
                h, w = min(TILE, height - y), min(TILE, width - x)
                p = _places(y - 1, x - 1, h + 2, w + 2, height, width, nodes)
                if np.isnan(p[..., 0]).all():
                    continue
                normals, touched = _normals(p, top)
                need, new = [tuple(int(v) for v in k) for k in np.argwhere(touched.any(0))], []
                if len(need) > KEPT:
                    log("  a torn piece of the surface was left out")
                    continue
                now = used.max() + 1
                used[[where[k] for k in need if where[k] >= 0]] = now
                for k in need:
                    if where[k] < 0:
                        s = int(used.argmin())
                        if held[s] is not None:
                            where[held[s]] = -1
                        held[s], where[k], used[s] = k, s, now
                        new.append((k, s))
                list(pool.map(load, new))
                out[y:y + h, x:x + w] = _brightest(p, normals, top, where, blocks)
            log(f"  3D ink map: row {n + 1} of {len(rows)}")
    return out
