# How the models were trained

These are the scripts as they were run, not a finished tool: terse, with fixed file names, and with folders and pictures that you have to fetch first. They are here so that the method is open and can be checked. MIT licence, like the rest of the code. To teach the letter reader a new hand, use `stichoi teach`, which needs none of this.

## `reader/`: the letter reader (`readers/reader.pt`, `readers/fonts.pt`)

About 2.5 hours on 4 processors, without a graphics card.

1. `fonts.py` cuts letters from the free fonts listed in `fonts.csv` ([google/fonts](https://github.com/google/fonts), commit ba5b6e5). `hand.py` draws letters from our own stroke descriptions.
2. `train.py 8000 fonts_only.pt` teaches a new network on made-up lines of both. This is `readers/fonts.pt`.
3. `tune.py 1` teaches it on columns 13 to 20 of PHerc. 1667.
4. `teach.py m1667.pt p4_a.pkl` lets that reader place columns -6, -7, -8 and -12 of PHerc. Paris. 4; `tune.py 2 m1667.pt p4_a.pkl open_a.pt 1200` teaches it on them.
5. Steps 4 again, with the lines cut anew by `open_a.pt`, starting from `m1667.pt`. The result is `readers/reader.pt`.

`gold.py` and `nic.py` read the two editions used for teaching. They are under copyright and not included.

## `ink/`: the ink models of the clearer pictures (`readers/ink-paris4.pt`)

About 25 minutes for each model on 4 processors, after about two hours of downloads. `scan.py` chooses the windows by the 1.129 µm picture alone, `dget.py` downloads the layers there, `tr6.py` trains (runs in `d6.sh`; it starts from `G/base.pt`, the first stage of the older models). `d1.py`, `d2.py` and `truth26.py` are the tests, `leak.py` and `leak2.py` check by scan position that no scored place was taught.

## `ink/`: the older ink models (`readers/ink-columns.pt`)

About two hours on 4 processors. `Gget.py` downloads the layers around the surface for the columns, `cropv.py` cuts them out, `train.sh` gives the runs, and `tr4.py` trains. `g4.py` and `g6.py` are the two tests in [docs/tests.md](../docs/tests.md). `tr.py`, used for the very first run, was an earlier form of `tr2.py` with the same model, loss and sampling; it is not included. The network is the class `Ink` in `stichoi/sharpen.py`.

**What it learns from.** The target is the organisers' ink picture (the brighter of the 2.4 and 1.129 µm one where both exist), at each pixel. No letter label is used as a target. The known text only helped to find the written lines (`place.py`), and so chose where, and how often, training pieces were cut.
