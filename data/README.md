# Places of 3,866 letters on two Herculaneum scrolls

Made with `stichoi label` from the scholars' readings and the organisers' ink pictures. 2,234 of the letters are marked as trusted (`sure`).

| Scroll | Segments | Letters | Trusted | Volume of `scan_x`, `scan_y`, `scan_z` |
|---|---|---|---|---|
| PHerc. Paris. 4 | 11 | 2,806 | 1,569 | 20260411134726 (2.4 µm) |
| PHerc. 1667 | 3 | 1,060 | 665 | 20251217075048 (2.399 µm) |

| File | Contents |
|---|---|
| `letters.csv` | one row per letter and segment |
| `inklabels/`, `masks/` | per segment: the ink picture's own ink inside the trusted letters, and the area they cover; 0 or 255, on the canvas of the 1/8 ink picture (19.2 µm per pixel) |
| `both-scans.csv`, `join_pictures.py` | 37 surfaces of PHerc. Paris. 4 with ink pictures from both scans, and a script that downloads and joins them |
| `clearer/` | nine 2023 surfaces of PHerc. Paris. 4 in the way of [`pictures/`](../pictures/README.md), for `tests/clearer.py`; surface 20230929220926 with ink model D alone, because E saw part of its column -15 |
| `sharpened/` | the same nine surfaces with the older ink models, for `tests/reading.py`: the organisers' 2.4 µm ink picture averaged with one model of `readers/ink-columns.pt` that was not taught on the columns there that the letter reader does not know |
| `load.py` | example: letters as points in the scan, and a label with its mask at the size of a surface volume |

195 rows of PHerc. Paris. 4 are places where the editors read no letter; there `letter` is empty too. So 2,611 rows name a letter. 1,349 of the 2,234 trusted places are on columns that the reader was taught on.

Fields of `letters.csv`: `column`, `line`, `letter_in_line` count from 1 as in the edition used. `letter` is the letter of the edition, only for PHerc. Paris. 4; for PHerc. 1667 it is empty, because the licence of that edition does not let us copy it: run `stichoi label` with your own transcription to fill it in. `taught` is 1 for columns that the reader, or an ancestor of it, was taught on. The other fields are explained in [docs/files.md](../docs/files.md).

**How right are they?** On PHerc. 1667, 535 of 561 trusted letters lie within half a letter of the places published by [nerln/pherc1667-letters](https://github.com/nerln/pherc1667-letters) (396 of 404 in a stricter test, with readers that never saw the column). That set has more letters of that scroll than this set. On columns of PHerc. Paris. 4 that the reader was not taught on (885 trusted letters; column -11 came later and was not checked), 39 of 50 were judged right by eye (by an AI model), 4 wrong and 7 unclear. Where a letter is trusted on two segments of PHerc. Paris. 4 (16 letters), both give the same place in the scan within half a letter. Letters that are not trusted can be a whole line off. No papyrologist has checked any of them.

**What are they good for?** Testing ink pictures letter by letter, moving known letters to new scans or surfaces, teaching a letter reader. **Not** for training an ink model: the ink is copied from the organisers' model, and in two tests such training made a small model worse.

**Sources.** Readings: PHerc. Paris. 4, [Digital Corpus of Literary Papyri, TM 989336](https://papyri.info/dclp/989336), CC BY 3.0, after ZPE 229 (2024); PHerc. 1667, Angelotti et al. 2026 ([arXiv 2606.29085](https://arxiv.org/abs/2606.29085)). Scans, surfaces and ink pictures: Vesuvius Challenge. This folder is CC BY-NC 4.0, like the challenge's data; the scripts are MIT.
