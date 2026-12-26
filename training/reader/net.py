import torch, torch.nn as nn


class B(nn.Module):
    def __init__(s, a, b, st=(1, 1)):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(a, b, 3, st, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b)
        )
        s.s = nn.Conv2d(a, b, 1, st) if a != b or st != (1, 1) else nn.Identity()

    def forward(s, x):
        return torch.relu(s.f(x) + s.s(x))


class Net(nn.Module):  # convolution only: it sees about two letters at a time, so it cannot learn words
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2), nn.BatchNorm2d(32), nn.ReLU(), B(32, 48, (2, 2)), B(48, 80, (2, 1)), B(80, 112, (2, 1))
        )
        s.h = nn.Sequential(nn.Dropout(0.15), nn.Conv1d(112 * 4, 192, 3, 1, 1), nn.BatchNorm1d(192), nn.ReLU(), nn.Conv1d(192, 25, 1))

    def forward(s, x):
        z = s.c(x)
        return s.h(z.flatten(1, 2)).permute(2, 0, 1).log_softmax(-1)  # T,N,25 ; class 24 = blank
