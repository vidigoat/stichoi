"""The letter reader: a small network that sees about two letters at a time, so it cannot learn words."""
import os

import numpy as np
import torch
import torch.nn as nn

from .alphabet import FREQUENCY, LETTERS
from .picture import rows, strip

FRAME = 4                                                               # reading pixels per output step


class _Block(nn.Module):
    def __init__(self, a, b, stride=(1, 1)):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False),
                               nn.BatchNorm2d(b))
        self.s = nn.Conv2d(a, b, 1, stride) if a != b or stride != (1, 1) else nn.Identity()

    def forward(self, x):
        return torch.relu(self.f(x) + self.s(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(1, 32, 5, (2, 2), 2), nn.BatchNorm2d(32), nn.ReLU(), _Block(32, 48, (2, 2)), _Block(48, 80, (2, 1)),
                               _Block(80, 112, (2, 1)))
        self.h = nn.Sequential(nn.Dropout(.15), nn.Conv1d(112 * 4, 192, 3, 1, 1), nn.BatchNorm1d(192), nn.ReLU(), nn.Conv1d(192, 25, 1))

    def forward(self, x):                                               # steps, batch, 24 letters and "nothing here"
        return self.h(self.c(x).flatten(1, 2)).permute(2, 0, 1).log_softmax(-1)


def load(path):
    n = Net()
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: no such file")
    try:
        n.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    except Exception as e:
        raise ValueError(f"{path}: not the weights of a Stichoi reader ({type(e).__name__})") from None
    torch.set_flush_denormal(True)
    return n.eval()


class Line:
    """One row of writing: where it runs (reading scale) and the letter probabilities along it, one row of 25 per FRAME pixels."""

    def __init__(self, row, x0, y, p):
        self.row, self.x0, self.y, self.p = row, x0, y, p

    def at(self, x):
        return self.y[min(max(int(x) - self.x0, 0), len(self.y) - 1)]


def read(net, picture):
    out = []
    for r in rows(picture.a):
        x0, y, s = strip(picture.a, r)
        w = s.shape[1] // 4 * 4
        with torch.no_grad():
            p = net(torch.tensor(s[None, None, :, :w]))[:, 0].exp().numpy()
        out.append(Line(r, x0, y, p))
    return out


def evidence(p, temperature=.7, floor=.015):
    """Letter probabilities as one row of evidence per letter place (24 letters and "hole"), with empty rows where a gap is wide.
    Returns the rows, the best guess as text, and the step of each row (-1 for a gap)."""
    a, ink, found, i = p.argmax(1), 1 - p[:, 24], [], 0
    while i < len(a):
        if a[i] != 24:
            j = i
            while j + 1 < len(a) and a[j + 1] == a[i]:
                j += 1
            found.append((np.average(np.arange(i, j + 1), weights=ink[i:j + 1]), p[i:j + 1, :24].sum(0)))
            i = j + 1
        else:
            i += 1
    if len(found) < 2:
        return [], "", []
    x = np.array([f[0] for f in found])
    pitch = min(max(np.median(np.diff(x)), 6), 15)
    out, text, at = [], "", []
    for k, (_, q) in enumerate(found):
        if k:
            for _ in range(min(int(round((x[k] - x[k - 1]) / pitch)) - 1, 12)):
                out.append(np.zeros(25))
                text += "·"
                at.append(-1)
        q = q / q.sum()
        q = (1 - floor * 24) * q + floor
        r = np.zeros(25)
        r[:24] = temperature * np.log(q / FREQUENCY)
        r[24] = -1.5                                                    # a hole in the papyrus edition is no support
        out.append(r)
        text += LETTERS[q.argmax()]
        at.append(x[k])
    return out, text, at
