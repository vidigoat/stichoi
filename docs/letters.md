# The letter tools

`stichoi` measures its ink pictures by the letters that can be read in them. The tools for that work on their own too: they find which text a picture shows, set a known text under the ink letter by letter, draft a text nobody has read, and compare ink pictures by their letters. No hand-drawn boxes are needed. The reader has to know the scribe's hand; it knows PHerc. Paris. 4 and PHerc. 1667.

A draft of an unknown text has gaps and errors: it is a start for a papyrologist, not a reading.

![An ink picture, the text found and set under it, and the trusted letters](steps.png)

*PHerc. Paris. 4, a published column that the reader was not taught on. Green: trusted, seen by the reader. Orange: trusted, placed by its neighbours. Grey: not trusted.*

| What we tested on published columns | Result |
|---|---|
| Reading without the text (`read`), eight of the nine published columns of PHerc. Paris. 4 that were kept from the letter reader and its settings | It shows **612 letters where the editors read 1,379; 511 of the 612 (84%) are right** (38% if the edition's letters are shuffled). Pictures improved with `sharpen` and `blend`. On the 2.4 µm pictures as published: 226 shown, 84% right, on five columns |
| The same on 28 mirrored pictures, none of them used to set the limit | 0 letters shown, against 3,037 on the pictures as they are |
| Finding the text (`find`), PHerc. Paris. 4, columns not taught before | **10 of 12** among 1 million letters of Herculaneum papyri with the improved pictures (one of them just at the limit), 7 without; no wrong name. Among 171 million letters of Greek, without: 5, and **one wrong name** |
| Placing letters (`label`), PHerc. 1667, against the places [another project](https://github.com/nerln/pherc1667-letters) found | 396 of 404 trusted letters (98%) within half a letter, on columns the reader never saw |
| Teaching an earlier reader on lines the tool placed itself | PHerc. Paris. 4: from 37.8% to 52.5% of the letters. PHerc. 1667: from 38.6% to 48.0% |
| Joining the organisers' two ink pictures (`blend`) | PHerc. Paris. 4: from 57.3% to 62.9% of the letters (chance 33 and 34%). PHerc. 1667: **no gain** |

A column that the tool cannot place cannot be compared, so it is left out. The numbers for `read` and `find` on improved pictures were checks, not tests with a mark set beforehand, and most of these columns had served in our earlier tests; on the 2.4 µm picture alone `sharpen` missed its mark for `read`. 
**What did not work:** training an ink model on the labels (failed twice), finding enough columns on PHerc. 1667 with a reader that never saw that scroll (3, 4 were needed), and finding surviving texts on unread surfaces of 14 Herculaneum pieces (none found; most are too faint for a miss to mean much). No new text has been identified.

[All tests, with their limits and failures](tests.md)

## Try it on a real column

`examples/` holds an ink picture of PHerc. Paris. 4 and the open edition of that scroll. The reader was not taught on this column, but the limits of `read` were set on it and two others. Four commands, two to four minutes; the first run is slower:

```
stichoi library herculaneum.npz --get herculaneum --add examples/PHercParis4.xml
stichoi find examples/column.jpg --um 19.2 --reader readers/reader.pt --library herculaneum.npz
stichoi label examples/column.jpg --um 19.2 --reader readers/reader.pt --text examples/PHercParis4.xml --out labels/
stichoi read examples/column.jpg --um 19.2 --reader readers/reader.pt --out drafts/
```

The first downloads a million letters of Herculaneum papyri. The second should name `P.Herc. Paris. 4, Col -2` at about 110 points, where chance reaches 13. The third sets the text under the picture, as at the top of this page: look at `labels/column-Col_-2.jpg`. The fourth reads the column without its text: compare `drafts/column-draft.jpg`.

Without a scroll or a download, `stichoi demo practice/ --reader readers/reader.pt` draws a damaged practice page and runs the same steps on it in 15 seconds to 2 minutes. `python tests/paris4.py work/` and `python tests/reading.py work/` repeat three rows of the table above from the public pictures, without `sharpen`, in about 10 minutes: joined pictures, reading without the text, and columns found (also 7 of 12, but with -9 in place of -1, because the edition and the pictures searched differ a little). `python tests/reading.py work/ sharp` gives the first row and the 10 of 12, from the nine improved pictures in [`data/sharpened/`](../data/README.md), in 2 to 5 minutes.

## Use it on a scroll

You need an ink picture of a flattened surface. The pixel size is read from names such as `...-2.4um-...-ds8.jpg`; otherwise add `--um 19.2` (micrometres) to each command.

**1. Join the ink pictures you have** (optional). Two scans or two models can see different strokes of the same letters. It helps when both pictures are good; step 6 tells whether it does.

```
stichoi blend PICTURE-A.jpg PICTURE-B.jpg --out joined.png
```

On PHerc. Paris. 4, start from the [clearer pictures](../README.md) or make one with `sharpen`.

**2. Collect texts.** This downloads the Herculaneum papyri of the Digital Corpus of Literary Papyri in half a minute. `--add` takes your own: transcriptions, plain text, TEI or EpiDoc files, libraries, or folders of them.

```
stichoi library herculaneum.npz --get herculaneum
stichoi library mine.npz --add herculaneum.npz examples/PHercParis4.xml transcription.txt
```

A text can only be found if it is in the library. The recently read scrolls PHerc. Paris. 4 and PHerc. 1667 are **not** in that download. The first is in `examples/`; the second is published in [arXiv 2606.29085](https://arxiv.org/abs/2606.29085), whose licence does not let us copy it. More collections: `papyri` (all literary papyri of the corpus), `perseus` and `first1k` (Greek literature, about 170 million letters together). A bigger library makes the search slower, and wrong names likelier. Number tables and diagram letters are left out, because they match faint letters by chance (`--tables` keeps them).

**3. Which text is it?**

```
stichoi find joined.png --um 19.2 --reader readers/reader.pt --library mine.npz
```

Points say how well the letters fit a text. The library written backwards shows how many points chance reaches on the same picture, and a text is named if it stands 10 points above that. `x` is the left edge of the stretch that matched, `y` its last line. The line "45 of 60 stretches read like Greek" tells how much of the picture the reader can read, whatever the text. If that is near zero, a miss says nothing. If it is high, the text is probably not in the library.

**4. Set the text on the picture**, letter by letter.

```
stichoi label joined.png --um 19.2 --reader readers/reader.pt --text transcription.txt --mesh SURFACE.tifxyz --out labels/
```

`--mesh` adds the place on the scan. It is the folder with `meta.json`, `x.tif`, `y.tif` and `z.tif` of the same segment.

**5. No known text? Draft one.**

```
stichoi read joined.png --um 19.2 --reader readers/reader.pt --mesh SURFACE.tifxyz --out drafts/
```

Every letter gets a probability from the ink and from which Greek letters follow each other. `*-draft.txt` shows the letters at 0.4 or more and a dot for the others, `*-draft.jpg` sets them under the ink, `*-draft.csv` lists all with their places. Always compare with the ink: where the ink is weak, the tool prefers what is common in Greek.

![A draft made without knowing the text, set under the ink](read.png)

*Column -14, which neither the reader nor the ink model used here was taught on, read without its text. The editors read: ΟΥ ΜΗΝ ΠΡΟΧΕΙΡΩΣ ΓΕ / ΤΟΥΤ ΕΡΓΑΖΕΤΑΙ ΚΑΘΑ / ΠΕΡ ΑΛΛΟ ΤΙ ΤΩΝ ΚΑΤΑ / ΜΟΥΣΙΚΗΝ Η ΤΡΙΤΟΝ Υ / ΠΟΤΙΘΕΝΑΙ ΤΙΝΕ. Of the 79 letters shown in the whole column, 66 are right; it is the best of the eight columns by the share of letters shown.*

**6. Compare ink pictures or ink models** by the letters of a known text that can be read in them. This needs no hand-drawn labels.

```
stichoi score PICTURE-A.jpg PICTURE-B.jpg joined.png --um 19.2 18.1 19.2 --reader readers/reader.pt --text transcription.txt
```

**7. Teach the reader a hand** from lines it placed firmly, and use it on columns it was not taught on. It takes about 5 minutes for each of the two rounds on 4 cores. `--columns` names the columns to teach from.

```
stichoi teach joined.png --um 19.2 --reader readers/reader.pt --text transcription.txt --columns "col 6" "col 7" --out reader-taught.pt
```

[How to write a transcription, and what the output files contain](files.md)

## How it works

1. **Rows.** It follows the rows of writing, also in tilted columns.
2. **Letters.** A small network reads each row. It sees about two letters at a time, so it cannot learn words. Its output is kept as probabilities, not as a reading.
3. **Search.** For each stretch of about 4 to 6 cm, the probabilities of consecutive lines are scored together against every place in the library.
4. **Chance.** The same search runs on the library written backwards: the same letters, no real text. A text is named only if it stands 10 points above the best backwards score of that picture.
5. **Placing.** Lines of the text are matched to rows so that their order agrees with the page. The line spacing is measured from the page itself. Then letters are placed along each row.
6. **Reading without a text.** The letter probabilities are combined with how often each run of four letters occurs in the Herculaneum papyri (PHerc. Paris. 4 and PHerc. 1667 left out). A stretch is shown only if it and the lines around it, taken together, read clearly better forwards than backwards. So a bad row beside good ones can still show letters.
7. **Doubt.** `label` refuses a column unless it stands 5 standard deviations above the same lines with their letters shuffled, and unless a quarter of its lines, at least 4, share one left margin. A letter counts as `sure` only if its line stands on that margin, the reader sees it or letters on both sides of it, and the ink there looks like the scribe's own shape of that letter.

## Related work

Matching damaged Greek against a text library goes back at least to Greek-BLAST ([Williams et al., 2014](https://acwio.github.io/pubs/escience2014.pdf)). Linking each letter of a transcription to its place on a papyrus image was the aim of the Würzburg project [Anagnosis](https://nbn-resolving.org/urn:nbn:de:bsz:15-qucosa-201561). Finding known passages in noisy machine readings and training on them again was shown for Arabic-script manuscripts by [ACDC](https://khoury.northeastern.edu/home/dasmith/smith-chr-2023.pdf) (Smith et al., 2023).

On PHerc. 1667, [ChaseHendrick/Scrolls](https://github.com/ChaseHendrick/Scrolls) places published lines on ink maps, tests them against decoy texts and fine-tunes a letter reader. [nerln/pherc1667-letters](https://github.com/nerln/pherc1667-letters) publishes the positions of 1,517 letters, with ink labels and 3D strokes made from them. It found that such labels help an ink model on the same scroll and not on others.

Stichoi joins these steps for scroll scans: it searches a library instead of one given text, scores several lines together, measures chance on the same library written backwards, and exports the placed letters with their positions on the scan.

