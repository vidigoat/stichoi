# Clearer ink pictures of PHerc. Paris. 4

New ink pictures of the whole 2026 unrolling of this Herculaneum scroll: 28 surfaces, windings 10 to 129, 1.7 square metres of papyrus, in the organisers' names, size and grid, so that they open where theirs open. With a page to compare before and after, and the tool that made them.

![The same lines in the organisers' picture and in ours](docs/hero.png)

*Part of the published column -3, which neither our models nor the letter reader were taught on, from the files shipped here. The counts are for the whole column. Both pictures are shown with the same settings.*

**[Compare before and after](https://vidigoat.github.io/stichoi/)** · **[Download the pictures](pictures/README.md)** · **[Make one yourself](#make-one-yourself)** · **[All tests, failures included](docs/tests.md)**

## What is better, and by how much

| Test on places that our models and the letter reader were not taught on | Organisers' picture | Ours |
|---|---|---|
| **Known text**: letters of the edition that our automatic letter reader gets right, nine published columns, 1,330 letters | 55.9% | **64.8%** (gain 6.5 to 11.5 points) |
| **The same on the finished pictures** of the 2026 unrolling, the files shipped here: eight of these columns, 1,226 letters | 57.4% | **67.0%** (gain 6.5 to 12.6 points) |
| **Human ink labels** of the organisers, six surfaces: average precision | 0.879 (0.891 with its best blur) | **0.910** |
| The same: share of the blank area marked as ink, at the brightness where 80% of the ink is found | 7.9% (7.3%) | **5.2%** |
| **Deep in the scroll**, windings 46 to 123, where no text is known: letters that the organisers' 1.129 µm picture shows too, above chance, 16 places, 840 letters | 28.5% | **35.6%** (gain 3.9 to 10.4 points) |

By chance, with the letters of each line shuffled, 32% count as right in the organisers' picture and 35% in ours, so the gain above chance in the first row is 6.1 points. The deep test measures agreement between two scans, not truth; by eye the difference there is small ([four of the 16 places](docs/tests.md#deep), best and worst included), and its places were chosen where the 1.129 µm picture shows most letters. The areas our models were taught on touch a few edge letters of some of these columns; without those letters [the gain is as large](docs/tests.md). The rule of each letter test was written down before any letter was counted; the label rows for this average were added after first results. The organisers' models were probably trained on some of these labels and columns. `tests/clearer.py` [repeats rows 1, 3 and 4](#check-the-numbers) in a simpler form (57.1% and 66.8%, on eight columns). [All tests, failures included](docs/tests.md)

**How.** The 1.129 µm scan of this scroll shows ink that the 2.4 µm scan shows only faintly, but its ink pictures cover less than half of the papyrus: 69% on the outermost windings, under 30% deep inside. We taught a small ink model, which sees only the 2.4 µm scan, to draw what the 1.129 µm picture shows at the same place (and the organisers' picture of four published columns). Then it runs over the whole scroll. Its picture is averaged with two of the organisers' that see the same 2.4 µm scan in other ways: their ink picture of the surface, and their newest 3D ink map v12A, which we draw on the surface.

Each of the three alone reads fewer letters than any average of them, and all three together read the most: 64.8%, against 60.8% without our model.

**Limits.**

- PHerc. Paris. 4 only. The same recipe failed on PHerc. 139 and 9B, showed no clearer letters on PHerc. 814, and an older one failed on PHerc. 1667.
- Not every place gains: one of the nine columns lost a letter in the first test, three of the 16 deep places got worse, and one of the six labelled surfaces scores lower than before.
- The models behind all three pictures learned from marks or pictures of this scroll. Letters seen by a reader are not a reading by a papyrologist.
- No new text is claimed.

## Use the pictures

- **In the browser:** the [before and after page](https://vidigoat.github.io/stichoi/) moves both pictures together, side by side or with a divider, and gives a link to any place.
- **In VC3D, napari, neuroglancer:** `stichoi export` writes the JPEG and an OME-Zarr under the organisers' names; [how to open them](docs/viewers.md).
- **In Python:** `pictures/load.py` cuts out pieces and turns a pixel into a position in the scan, and back.
- **To make ink labels:** `stichoi export --labels` writes candidate `inklabels` and `supervision` Zarrs like the organisers': ink above 0.7, blank below 0.15, the rest left out. Where people have labelled ink on six surfaces, 94% of the pixels called ink are inside their letters, 59% of their ink is found, and 98% of the pixels called blank are blank. We have not taught a model on them.

Our pictures are greyer than the organisers', because three views agree less often than one. Where you use a threshold of 0.5 on theirs, use 0.36 on ours: about the same area counts as ink. Compare the two before you rely on a stroke that only ours shows.

## Make one yourself

Python 3.12 or newer. No graphics card needed.

```
git clone --single-branch https://github.com/vidigoat/stichoi     # without the pictures and the page, which are 900 MB more
cd stichoi
pip install torch --index-url https://download.pytorch.org/whl/cpu     # saves 4 GB of graphics card files
pip install .
stichoi sharpen 20231016151002 --ink readers/ink-paris4.pt --x 2000 3000 --out clearer.png     # a strip, about a minute
stichoi export clearer.png --segment 20231016151002 --out exported/
```

`sharpen` takes the name of any PHerc. Paris. 4 segment for which the organisers have a 2.4 µm surface volume and ink picture. For each 2 x 2 cm it downloads about 270 MB, which it does not keep, and takes about 7 seconds on 4 cores with a fast connection. Drawing the 3D map takes half a minute more for a surface of 40 cm². `--x` does only a strip; leave it out for the whole surface. `--no-map` leaves the 3D map out. The two models are in one file; [`readers/README.md`](readers/README.md) says which places each was taught on, and `--models` chooses.

The [training scripts](training/README.md) are included. Teaching takes about 25 minutes for each model on 4 cores.

## Check the numbers

```
pip install zarr pytest
python tests/paris4.py work/       # downloads the organisers' pictures and scores them
python tests/clearer.py work/      # about 5 minutes: letters and human labels, theirs against ours
python -m pytest tests             # the tests of the code
```

## How we know: the letter tools

Pixel scores need hand-drawn labels. We count letters instead: the tool sets a known text on the picture, line by line, and counts which letters a small letter reader gets right without being told. The same package can also find which text a picture shows, place each letter in the scan, and draft a text that nobody has read. [What they do and how well](docs/letters.md).

## Related work

The ink pictures we start from and learn from are the organisers' [ink_canonical_2um](https://huggingface.co/scrollprize/ink_canonical_2um) and their 1.129 µm pictures. The organisers' whole-scroll 3D ink map of this scroll is [ink_paris4_3d_4.8um_gambiarra](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra). That the 1.1 µm scan makes illegible parts readable is reported in [arXiv 2606.29085](https://arxiv.org/abs/2606.29085). Averaging outputs of several ink models was tried in [inkbench](https://github.com/Alex55288/inkbench), and fine ink maps as labels for 9 µm scans in [vincentl065's ink labels](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels). Whole-scroll viewers of this scroll exist, such as the [Paris 4 Ink Map](https://huggingface.co/spaces/SharpMeow/paris4-ink-map). Related work on letters is listed [there](docs/letters.md#related-work).

## Sources and licences

- **Code**, the [training scripts](training/README.md) included: MIT licence.
- **Model weights** (`readers/`): our rights in them are under the MIT licence too, as with the organisers' [ink_9um](https://huggingface.co/scrollprize/ink_9um). `reader.pt` and `ink-paris4.pt` learned from the challenge's scans and pictures, whose own terms (CC BY-NC 4.0) we cannot change. `fonts.pt` used no scroll data.
- **Text of PHerc. Paris. 4** (`examples/PHercParis4.xml`, unchanged, and the letters in `data/` and `docs/steps.png`): [Digital Corpus of Literary Papyri, TM 989336](https://papyri.info/dclp/989336), CC BY 3.0. The edition it follows is in ZPE 229 (2024), p. 1-13.
- **Scroll pictures** and what is made from them (`examples/column.jpg`, `docs/`, `data/`): Vesuvius Challenge, CC BY-NC 4.0.
- **Letter counts** (`stichoi/greek4.npz`): from the Herculaneum papyri of the Digital Corpus of Literary Papyri, CC BY 3.0.
- **Libraries** are not shipped; `stichoi library --get` downloads them at fixed versions: [Digital Corpus of Literary Papyri](https://github.com/DCLP/idp.data) (CC BY 3.0), [Perseus](https://github.com/PerseusDL/canonical-greekLit) and [First1KGreek](https://github.com/OpenGreekAndLatin/First1KGreek) (CC BY-SA 4.0).
