import torch, torch.nn as nn, torch.nn.functional as F


def cb(a, b, s=1, d=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, d, d, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class R(nn.Module):
    def __init__(s, c, d=1):
        super().__init__()
        s.a = cb(c, c, 1, d)
        s.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(s, x):
        return torch.relu(x + s.b(s.a(x)))


class Ink(nn.Module):
    """16 layers at 9.6 um in, ink at 19.2 um out"""

    def __init__(s, ch=16, w=32):
        super().__init__()
        s.i = nn.Identity()
        s.d1 = nn.Sequential(nn.Conv2d(ch, w * 3 // 2, 4, 2, 1, bias=False), nn.BatchNorm2d(w * 3 // 2), nn.ReLU(), R(w * 3 // 2))
        s.d2 = nn.Sequential(cb(w * 3 // 2, w * 2, 2), R(w * 2))
        s.d3 = nn.Sequential(cb(w * 2, w * 3, 2), R(w * 3), R(w * 3, 2))
        s.d4 = nn.Sequential(cb(w * 3, w * 4, 2), R(w * 4))
        s.u3 = cb(w * 7, w * 2)
        s.u2 = cb(w * 4, w * 2)
        s.u1 = cb(w * 2 + w * 3 // 2, w)
        s.o = nn.Conv2d(w, 1, 1)

    def forward(s, x):
        a = s.d1(s.i(x))
        b = s.d2(a)
        c = s.d3(b)
        d = s.d4(c)
        up = lambda z: F.interpolate(z, scale_factor=2, mode="nearest")
        return s.o(s.u1(torch.cat([up(s.u2(torch.cat([up(s.u3(torch.cat([up(d), c], 1))), b], 1))), a], 1)))[:, 0]
