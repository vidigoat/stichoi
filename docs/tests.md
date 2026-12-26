# Tests of Stichoi

For each main test the rule and the pass mark were written down before the run; we have only our own log to show for that. Checks without a pass mark set beforehand are marked with "check". Failures are included. All tests on PHerc. Paris. 4 except "From public data alone" used the edition of Cronache Ercolanesi 54; the package ships the open edition of the Digital Corpus of Literary Papyri, which has almost the same letters and a full column -11.

**Simulated damage.** 40 passages of six lines from papyri and Greek literature, 30% of the letters blank and half of the rest wrong, searched among 171 million letters. The right passage came first and stood above the limit in 40 of 40. Shuffled lines passed the limit in 0 of 40. With the true text taken out of the library, a wrong text passed in 0 of 40; the closest came to 26.3 against a limit of 27.5, and 0 of 40 still allows a rate of up to 7%.

**PHerc. 1667.** Eight published columns that the reader had not trained on. 3 were found and 4 were needed: **failed**. The reader and the line finder were improved after that, and with readers that each skipped the column in question 7 of the 8 were named. On six further, weaker columns kept for confirmation, 1 was found. So with a new hand expect to find only the clear columns first, and teach the reader on those.

**From one scroll to the other.** A reader taught on fonts and PHerc. 1667 only, never on PHerc. Paris. 4, searched the pictures of PHerc. Paris. 4. It named five columns rightly (73, 58, 52, 24 and 16 above chance), and no other text came above 4.8. Four of them were already expected; four further ones were needed for a pass and one came: **missed**.

**Does it read like Greek? (check)** `find` compares the guessed letters with the library's Greek read forwards and read backwards. On the 11 pictures of PHerc. Paris. 4, 62% of 383 stretches stand at 7 points or more. On the same pictures mirrored, none does; the highest reaches 5.0. The limit of 7 was chosen from other pictures of the same scroll.

**PHerc. Paris. 4, first try.** Another scroll and another hand, published columns hidden among the Herculaneum papyri. Five columns were named rightly, one wrong text passed the limit by 0.3 points: **failed**.

**PHerc. Paris. 4, after teaching.** The reader was taught on lines of the four clearest columns. It then named 9 further published columns at 11.9 or more above chance. 4 were needed, and no other text came above 5.6: **passed**. The same with the `teach` command of this package, in two rounds, named 8 untaught columns and no other text. After the first of the two rounds one wrong text (a column of PHerc. 1667) stood at 12.2, above the limit of 10; the second round removed it. Three columns were missed.

**Teaching.** With the first reader, 37.8% of the letters are read right on eight weak columns of PHerc. Paris. 4. After teaching on lines that the tool itself placed on four other columns it is 52.5% (+14.7 points, 95% interval 12.1 to 17.2; 3 were needed): **passed**. After a second round, taught on some of the eight columns and read on the others in turn, it is 55.8% (+3.3 points, 1.4 to 5.2): **passed**. The same second round with readers that use only open files, starting from `readers/reader.pt`: from 57.3% to 60.4% on 995 letters (+3.1 points, 1.3 to 4.9; 3 were needed): **passed narrowly**. The lines of the eight columns were located by the taught reader, for both alike.

**Wrong texts for `label` (check).** With `readers/reader.pt`, at 15 places where a column of PHerc. Paris. 4 stands, we asked `label` for each of the 16 columns of the edition. It accepted the right one at 14 places, 10.5 or more deviations above its shuffled letters, and refused it at one. It accepted none of the 225 wrong ones; the closest reached 3.6. The limit of 5 was chosen on the same pages with an earlier reader, so this is not an independent test.

**How often a `sure` letter is wrong (check).** Made before the last correction of the line numbers. We judged 50 `sure` letters by eye, drawn at random from the columns the reader was not taught on, mixed with 20 letters moved on purpose. 35 stood on their letter, 4 did not, and 11 could not be judged because the ink there is too weak. Of the 20 moved letters, 13 were noticed, 4 were unclear and 3 were taken for right. The judge was an AI model (Claude) looking at the pictures, not a papyrologist. Of the letters that could be judged, 1 in 10 was wrong; if the unclear ones are worse, the true rate is higher.

**Compared with another project's letters.** [nerln/pherc1667-letters](https://github.com/nerln/pherc1667-letters) gives 3D positions for the letters of PHerc. 1667, placed by AI agents who drew a box around each letter. Stichoi placed the same text without using them, each column with a reader that had skipped this column in training. 6 of the 8 columns tried could be placed (15 to 20). Of 404 `sure` letters that are in both, 396 (98.0%) lie within half a letter step (1.85 mm) of theirs; the median distance is 0.49 mm and the largest 4.0 mm. Of the letters that Stichoi does not trust, about three in four do. The pass mark was 90% and 5 columns: **passed**. An earlier run with the reader taught on two scrolls, which had seen these columns, gave 96.8% (455 of 470); its first try gave 92.6%, because the two transcriptions number the lines of column 16 differently. The counts are those of the present version; the version tested first gave 387 of 395.

**The same letter on two segments (check).** Two segments of PHerc. Paris. 4 can carry the same lines. The same letter is then the same ink, so both must give the same place in the scan. 24 letters are `sure` on both segments (columns -3 and -4): all agree within half a letter, median 0.3 mm, worst 1.2 mm. This check and a review showed wrong line numbers in column -5 of an earlier version, which were then corrected. Letters that are not `sure` on both segments often disagree (up to 12 mm).

**The same with known places (check).** On practice pages like the one of `stichoi demo` the true place of every letter is known (`tests/error_rate.py`, 12 pages for each row, 234 letters each). Misplaced means off by more than half a letter:

| Letters rubbed out | Misplaced, all letters | Misplaced, `sure` letters | Misplaced, `sure` but rubbed out |
|---|---|---|---|
| 30% | 4.0% | 0.8% | 1.9% |
| 45% | 10.6% | 2.1% | 7.0% |
| 60% | 24.9% | 5.1% | 13.3% |

Real pages are harder than drawn ones, as the check by eye shows.

**Mistakes in the transcription (check).** With `readers/reader.pt` we replaced 328 letters of the text by others. The tool marked 77 of them (`reader_sees`) and named the letter that belongs there in 76. On the columns it was taught on it marked 61 of 131, on the others 16 of 197, because it only judges a letter between two that it sees clearly. On 2,451 unchanged letters it raised 12 marks. So a mark deserves a look, and no mark proves nothing: `sure` speaks for the place of a letter, not for the reading.

**Joining two public ink pictures.** The organisers publish ink pictures of PHerc. Paris. 4 from a 2.4 µm scan and, for many segments, from a 1.129 µm scan that covers part of the surface. We counted the letters that a fixed reader reads right in each (`stichoi score`), on the six columns of these segments that it was not taught on (67 lines, 885 letters). The kind of blend was chosen on three other columns.

| Picture | Letters read right | Right by chance | Edits per letter |
|---|---|---|---|
| 2.4 µm | 54.8% | 32.0% | 0.51 |
| 1.129 µm alone (gaps in the scan) | 42.9% | 23.3% | 0.60 |
| both joined with `stichoi blend` | 62.5% | 34.2% | 0.44 |

The joined picture gains 7.7 points (95% interval 5.1 to 10.5), or 5.5 points above chance (3.5 to 7.7): **passed**. (The first run, before later changes to the placing and with five of the six columns, gave 56.5% and 64.1%.)

![The same lines in the 2.4 µm picture, the 1.129 µm picture and the joined one](joined.png) The 1.129 µm picture alone: **failed**.

Four follow-up tests did not pass. *Two models of the same scan:* joining the 2.4 µm picture with the organisers' 3D model of that same scan gave +1.1 points on five further columns (531 letters, -3.1 to 5.1). *Another scroll:* on PHerc. 1667 joining gives nothing (50.4% against 50.9%, 1,063 letters, readers that never saw the column in question); the 1.129 µm picture alone is poor there. In our own repeat the six columns set aside could not even be placed; on five columns that the reader had been taught on, joining gave -1.7 points (-4.4 to 1.2). *Teaching:* one more round of teaching on joined pictures changed nothing (+0.1 points). *Search:* joined pictures do not make the search stronger in general (median change -1.2 points over nine columns). They did reveal one column that the 2.4 µm picture misses on its segment (19.0 above chance, from -1.8). Search both. `data/join_pictures.py` downloads and joins the pictures of all 37 surfaces that have both.

**Which public ink picture shows the most letters?** The same count, on columns the reader was not taught on:

| Public ink picture of PHerc. Paris. 4 | Letters counted | Against the 2.4 µm surface model on the same lines |
|---|---|---|
| 2.4 µm scan, 3D model 20260428123845 | 885 | -4.3 points (-8.4 to -0.1) |
| the same on five further columns | 531 | -4.7 (-10.7 to 1.4) |
| 1.129 µm scan, model 20260709123958 (gaps in the scan) | 885 | -11.9 (-20.2 to -3.6) |
| 2.4 and 1.129 µm joined | 885 | +7.7 (5.1 to 10.5) |

The surface model is 20260417190342. The reader learned this hand from its pictures, so the table favours it. The 3D model gives a volume; we used its projection, smoothed by 2 pixels, with the contrast chosen on three other columns.

**Do the labels improve an ink model?** Not so far. A small ink model was taught with an earlier version of these labels, with the scribe's shapes drawn in, and judged on four held-out columns of PHerc. Paris. 4 (377 letters). It read 38.2% of the letters, against 42.7% when taught from the public ink picture alone (difference -4.5 points, 95% interval -8.0 to -1.0): **failed**. About one letter in five was misplaced in that version, which may be one cause. In a second try the text was used without drawing anything: the ink model was trained through the fixed letter reader so that the right letters come out. On eight held-out columns (936 letters) that read 37.2%, against 43.7% without it and 52.5% for the public picture: **failed**. The rule left the last word to a reader independent of these labels, `readers/reader.pt`: 44.1%, 48.4% and 57.8%, the same order. *Averaging* our small model's picture with the public one gave +2.0 points, or +1.7 with that reader (-0.9 to 4.2); 3 were needed: **failed**. The labels copy the ink that the organisers' model already found, so there is little new in them for such a model. nerln/pherc1667-letters found gains on the same scroll and none on others.

**Places on the scan (check).** On PHerc. Paris. 4 segment 20231012184424 we rendered five patches from the volume at the places the tool computes. They match the published layers with correlation 0.9999 and no shift. This checks the step from the picture to the scan, not the letters.

## The clearer pictures of PHerc. Paris. 4

Each picture is the plain average of three that see the same 2.4 µm scan in different ways:

- **P**, the organisers' ink picture of the surface (model 20260417190342);
- **V**, their newest 3D ink map of the whole scroll (v12A), which we draw on the surface: the brightest value within 38 µm of it;
- **S**, two small ink models of our own, D and E (`readers/ink-paris4.pt`; 6A and 6B in the scripts), 1.2 million weights each. They see only the 2.4 µm scan and learned to draw the organisers' 1.129 µm ink picture of the same place, in eight windows of the 2026 unrolling each, and their picture of columns -6, -7, -8 and -12. No text was used.

All letters are counted with `readers/reader.pt`, which was not taught on any place scored here.

**The three together (test, passed).** The rule was written before any picture of V was made, and its last version, with one more way to draw V, before any letter was counted on one (the label scores below had been seen): how V is drawn on the surface was chosen on the four taught columns, in its favour; then the three-picture average had to beat P with S by at least 2 points with the 95% interval above 0. Nine columns (-1, -2, -3, -4, -5, -10, -11, -13, -14) of the 2023 surfaces, 1,330 letters of the edition:

| Picture | Letters right | Against the organisers' picture (95% interval) | Edits per letter |
|---|---|---|---|
| P, the organisers' picture | 55.9% | | 0.49 |
| V, their 3D map | 49.6% | -6.2 (-9.2 to -3.1) | 0.59 |
| S, our small models | 53.1% | -2.8 (-5.9 to 0.3) | 0.57 |
| P and V | 60.8% | +4.9 (2.4 to 7.4) | 0.46 |
| P and S | 62.6% | +6.7 (4.6 to 8.8) | 0.46 |
| **P, V and S: the pictures here** | **64.8%** | **+8.9 (6.5 to 11.5)** | **0.44** |

By chance, with the letters of each line shuffled, 31 to 35% count as right in every row. P, V and S beat P and S by 2.3 points (0.2 to 4.2). Eight of the nine columns gained, -13 lost one letter. Column -9 could not be placed. Counted above chance, the gain over P is 6.1 points. If whole columns are drawn again instead of lines, the interval of the gain over P is 5.6 to 11.8, over P and V 2.4 to 5.4, and over P and S -0.2 to 5.0: that V adds something to P and S is the weaker claim. *To disclose:* most of these columns had served in our earlier ink tests, some of which missed. V learned from marks that people made on this scroll, perhaps on some of these columns; the organisers' model behind P probably did too. `python tests/clearer.py` repeats the comparison of the first and last row in a simpler form, with only these two pictures to find the lines on: 57.1% and 66.8% on eight columns.

**The same on the shipped files (test, passed).** `stichoi` alone, on the finished pictures of windings 10 to 45 (`pictures/`) and the organisers' pictures of the same surfaces. It asked for at least 3 points with the interval above 0. Eight columns could be placed (-1, -2, -3, -5, -10, -11, -13, -14; not -4 and -9), 90 lines, 1,226 letters: **57.4% to 67.0%, +9.6 points (6.5 to 12.6)**. By chance 31.8% and 35.0%. Edits per letter 0.48 to 0.41. All eight columns gained. For every column the lines were found on the organisers' picture. The columns are not new, so this checks the files and does not add new evidence. [Letters by column](places.csv).

**The same on the first edition of the 2026 unrolling (test, passed).** The same windings as in the shipped pictures, on the organisers' surfaces `20260623...`, which are less tall. The letters of the edition were placed on them by their position in the scan. Nine columns (-1, -2, -3, -4, -5, -9, -11, -13, -14; eight of them also above, so this is a repeat on another unrolling, not nine new columns), 1,367 letters. The rule, written first, asked for at least 3 points over P with the interval above 0.

| Picture | Letters right | Against P (95% interval) |
|---|---|---|
| P | 50.4% | |
| V | 44.8% | |
| P and S | 56.8% | +6.4 (4.0 to 8.8) |
| **P, V and S** | **59.4%** | **+9.0 (6.5 to 11.5)** |

The three beat P and S by 2.6 points (0.9 to 4.3). The error per letter fell from 56.0% to 50.2%. A fourth picture, from a small model that looks at the 1.129 µm scan, added nothing where that scan exists (+0.4 points, -1.3 to 2.0): **failed**, and left out.

**An overlap at the edges, found afterwards.** Our two models start from a small model that was taught on columns -6, -7, -8 and -12 of the 2023 surfaces, and they were taught there too. The taught areas reach past the ends of the lines and touch the edge letters of five neighbours: -5, -9, -10, -11 and -13. On the 2026 surfaces that is 57 of the 1,367 letters (within 0.1 mm). Without them and the letters beside them (1,228 left): P 50.7%, P and S 57.8%, P, V and S 60.7%, a gain of 10.0 points over P (7.4 to 12.6). On the 2023 surfaces the five columns with no such overlap (-1, -2, -3, -4, -14; 705 letters) go from 58.2% to 69.5%. So the overlap did not make the gain. All 16 deep windows are at least 0.35 mm away from the areas of these four columns.

<a id="deep"></a>**The three deep in the scroll: passed.** The 16 windows and 840 letters of the next section, windings 46 to 123, each with the one small model that was not taught there. Letters found again in the 1.129 µm picture, above chance: P 28.5%, V 19.2%, P and S 32.4%, **P, V and S 35.6%**. That is 7.1 points more than P (3.9 to 10.4) and 3.3 more than P and S (0.7 to 5.9), and 13 of the 16 windows were better than P. The mark was 3 points with the range above 0. The limits given below hold here too: agreement between two scans is not truth, and the windows are better places than the average. The shipped pictures use both small models, this test one.

![Four of the 16 deep places](deep.jpg)

*Four of the 16 deep places, chosen by rank and not by looks: the 1st, 6th, 11th and 16th by gain. The last one got worse. By eye the difference is small. The pictures are the shipped ones, and one of their two small models was taught at the place; the numbers come from the test, with only the model that was not. We claim no reading of these places.*

**P and S alone, on known text and at depth (test, passed).** This came first. Both parts had to gain at least 3 points with the 95% interval above 0. The rule was written before the models were trained.

| Places the model was not taught on | Letters | Organisers' picture | Small model alone | Averaged | Gain (95% interval) |
|---|---|---|---|---|---|
| Nine published columns (-1, -2, -3, -4, -5, -9, -10, -13, -14), 2023 surfaces, letters of the edition | 995 | 58.2% | 55.0% | 62.8% | +4.6 (2.4 to 6.9) |
| 16 windows at windings 46 to 123, letters of the 1.129 µm scan found again, above chance | 840 | 28.5% | 24.9% | 32.4% | +3.8 (1.0 to 6.7) |

*A correction.* The first row was run on ten columns and gave +5.2 points. A check by scan position then found that column -15 lies partly in a training window of model E. It was taken out. The nearest training window to any other column is 0.30 mm away, on a neighbouring turn. The four taught columns lie closer to some places: parts of three of the 2023 surfaces are within about 0.2 mm of a taught place, on the neighbouring turn (31% of the area with human labels on 20231007101619, 11% on 20230929220926, 6% on 20231106155351). Leaving these parts out changes the label scores of P and of our picture by at most 0.002.

*Limits.* In the second row 10 of 16 windows gained and 6 did not. It measures agreement between two scans, not truth, and the models learned from the same kind of picture that judges them there, on other windings. The windows were chosen where the 1.129 µm picture shows most letters, so they are better places than the average. 

*Is it only averaging?* The organisers' two pictures averaged with each other gain +3.9 points (2.1 to 5.7) on the 1,367 letters of the 2026 surfaces, where P and S gain 6.4. Ours needs no 1.129 µm picture. Adding that picture to P and S gives +1.3 points more (-0.2 to 2.9).

**Against the organisers' human ink labels.** Six 2023 surfaces, 11.5 million judged pixels, 1,452 blocks of 2.5 mm. The rule was written before scoring, for P with S; the rows marked * were added after first results.

| Picture | Average precision (95% interval) | False ink where 80% of the ink is found |
|---|---|---|
| P, the organisers' picture | 0.878 (0.871 to 0.886) | 7.9% |
| P blurred by 3 pixels | 0.889 (0.881 to 0.896) | 7.6% |
| P blurred by 5 pixels, its best blur* | 0.892 (0.884 to 0.899) | 7.3% |
| S, small models alone | 0.865 (0.857 to 0.873) | 7.8% |
| V, best of four ways to draw it | 0.803 (0.793 to 0.813) | 17.7% |
| V, best blur* | 0.884 (0.874 to 0.893) | 8.0% |
| P and V* | 0.898 (0.891 to 0.905) | 5.5% |
| P and S | 0.899 (0.893 to 0.905) | 6.4% |
| **P, V and S*** | **0.911 (0.904 to 0.917)** | **5.0%** |

The pictures in `data/clearer/` score 0.910 and 5.2% (`tests/clearer.py`, which counts by grey level and gives 0.879 for P and 0.887 and 0.891 for its blurs): +0.032 over P (0.027 to 0.036) and +0.019 over P at its best blur (0.015 to 0.024), so most of the gain is not mere smoothing. On one surface of the six, 20230929220926, they are below P (0.905 against 0.914). The labels cover 3 to 7% of each surface, mostly letters that are plain to see. Their edges follow the organisers' picture, and their model was probably trained on them, so they favour that picture and also ours, which holds it. They are unfair to V, which marks thin grains in 3D and learned from other marks.

**Other scrolls: no.** The same recipe with fresh models on PHerc. 139 **failed** its test: against the organisers' human labels on seven surfaces the average precision went from 0.812 to 0.810, and a repair of the brightness gave 0.816 (first computed with a routine that treated pixels of equal brightness wrongly, which gave 0.820 for the organisers' picture; it failed either way). It was better on six of the seven surfaces and slightly worse on one large one (0.861 to 0.857), where false ink rose from 20% to 27%. More letters were found again in the 1.129 µm scan (+4.2 points, 0.3 to 7.9), but our reader sees about as many "letters" there in mirrored pictures, so that says little. On PHerc. 814 the pictures came closer to the 1.129 µm picture at 397 unseen places (average precision 0.543 to 0.609, by blur alone at most 0.558 under the rule), which **passed** its rule. But on the one surface with human labels, six letters, they got worse (0.905 to 0.875), and by eye no letter is clearer. So we do not count it as a success. On PHerc. 9B a model taught on seven surfaces was scored on an eighth with human labels: 0.865 to 0.868 (-0.030 to 0.031), where 0.02 was needed: **failed**. On PHerc. 1667 the older recipe made the picture worse. A likely reason: our two models start from a small model that had already been taught on PHerc. Paris. 4, 2,500 steps before their own 3,000. A model taught on this scroll for 3,000 steps from random weights is poor, and the average with it gets worse on seven of eight surfaces. Whether the head start or the longer teaching matters was not tested. Use the pictures and models for PHerc. Paris. 4 only.

**With `read` (test, missed).** These models were to replace the older ones below in the test of `stichoi read` if they gave at least 480 right letters and 82% right among those shown. They did not: columns -9 and -11 could not be placed, and on the other six columns 412 letters were shown and 330 (80.1%) right, where the older models gave 419 and 356 (85%). So the numbers for `read` stay with the older models, which had learned from more of the outermost columns.

### The older models

Models A, B and C (`readers/ink-columns.pt`), made first: the same size, taught in under two hours on 4 processors to draw what the organisers' ink pictures show (the brighter of the 2.4 and 1.129 µm picture where both exist) from the 2.4 µm scan alone. The letter labels are no target for it; the known text only chose where, and how often, training pieces were cut. Its picture is averaged with the organisers' 2.4 µm picture. `readers/reader.pt` counts the letters.

| Columns the ink model was not taught on | Letters | Organisers' picture | Small model alone | Averaged | Gain (95% interval) |
|---|---|---|---|---|---|
| PHerc. Paris. 4, eight columns | 936 | 57.8% | 55.2% | 62.2% | +4.4 (1.7 to 7.1): **passed** |
| PHerc. Paris. 4, columns -1 and -9, not used in any ink test before | 162 | 54.3% | 63.0% | 66.0% | +11.7 (5.4 to 17.9): **passed** |
| PHerc. 1667, taught there further | 781 | 45.7% | 20.9% | 38.3% | -7.4 (-10.4 to -4.6): **failed** |
| the same, taught more than twice as long | 781 | 45.7% | | 38.8% | -6.9 (-10.1 to -3.8): **failed** |

At least +3 points were needed each time. The first row is the fourth ink test on its eight columns; the three before it missed, which is why the second row was made. Column -11 was to be in it too, but could not be placed on the 2.4 µm picture. Two of the three models saw another column on the segment of -1 or -9. Averaging the picture with a blurred copy of itself gives nothing (57.4 to 57.8%), so the gain is not mere smoothing. Where a 1.129 µm picture exists, `blend` comes close (column -9, 89 letters: 60% joined, 63% averaged).

*Elsewhere in PHerc. Paris. 4 (check).* The ink model learned from the outermost columns only. On four known columns in the 2026 unrolling of the scroll the averaged picture helped `find` (points above chance add up to 190.6 instead of 136.7). On twelve unread strips it is not shown to help: they read like Greek at 11.5 points on average before and 11.8 after, better in 12 of 24 comparisons (each strip with two readers). The strips were picked for a high score on the organisers' picture, which works against the new one.

## The reader in this package

The tests above were made with earlier readers, which had also learned from pictures of letters whose licence does not let us share them. `readers/reader.pt` was made without them, from fonts, PHerc. 1667 (columns 13 to 20) and columns -6, -7, -8 and -12 of PHerc. Paris. 4.

**Its own test.** Written down before it was finished: search the PHerc. Paris. 4 pictures among 1.1 million letters of Herculaneum papyri; at least 4 untaught columns named, no other text. It named 7 of 12 (-2, -5, -4, -13, -3, -14 and -1, at 101 to 10.4 above chance; not -9, -10, -11, -15 and -16), and the best wrong text reached 6.1: **passed**.

**The same with a large library.** Among 171 million letters of Greek, 5 of the 7 hold. Column -1 is lost. In place of column -14 a star table of Ptolemy stood at 10.02, over the limit of 10: **one wrong name**. We then made `stichoi library` leave out number tables and diagram letters (0.4% of the library). With that the same search names 7 and none wrongly (-10 is gained, -1 stays lost), but this is a repair on the same pages, not a new test.

**From public data alone.** `python tests/paris4.py work/` downloads the 20 surfaces that carry published columns and repeats two of the tests with the open edition. It took 4 minutes after the downloads. It is a repeat on known pages, not a new test.

| | Points above chance (10 are needed) |
|---|---|
| Untaught columns named | -2: 101.5, -5: 38.0, -4: 33.1, -13: 25.1, -3: 24.7, -14: 19.4, -9: 14.7 (only in the joined picture) |
| Untaught columns not named | -1: 8.6, -10: 7.5, -11: 5.8, -15 and -16: not among the best places |
| Taught columns | -7: 280.6, -6: 227.3, -8: 227.0, -12: 172.9 |
| Best other text | 6.1 |

| Picture, five untaught columns (51 lines, 660 letters) | Letters read right | Right by chance | Against the 2.4 µm picture |
|---|---|---|---|
| 2.4 µm | 57.3% | 32.9% | |
| 1.129 µm alone | 46.1% | 25.1% | -11.2 points (-20.5 to -2.5) |
| both joined | 62.9% | 34.0% | +5.6 points (2.6 to 8.6); above chance +4.6 (2.1 to 7.1) |

One of the five columns, -9, is there only because the joined picture shows it, which favours joining a little.

The other checks, repeated:

| Check | Earlier reader | `readers/reader.pt` |
|---|---|---|
| Letters read, 2.4 µm picture and joined | 54.8%, 62.5% (+7.7 points) | 55.0%, 60.9% (+6.0 points before rounding, 3.4 to 8.5; above chance +4.7, 2.7 to 6.7; 855 letters) |
| Trusted letters by eye, another 50 with 20 decoys | 35 right, 4 wrong, 11 unclear | 39 right, 4 wrong, 7 unclear; 13 decoys noticed, 2 accepted |
| Letters sure on two segments, in the same place of the scan | 24 of 24 | 16 of 16 |
| Practice pages: wrong among `sure` letters, 30, 45 and 60% rubbed out | 0.8, 2.1, 5.1% | 0.9, 2.3, 4.8% |
| `sure` letters within half a letter of nerln's places (columns it was taught on) | 96.8% | 95.4% (535 of 561) |
| Stretches that read like Greek; the same mirrored | 62%; none | 52%; none |

`data/` was made with this reader.

## Reading without the text

**What `stichoi read` shows.** `python tests/reading.py work/ sharp` runs the command as it is on public pictures, finds the columns by itself and compares the letters shown with the open edition. Every letter that the editors read counts, on clear lines and on bad ones, and a letter shown in the column but on none of its lines counts as wrong. A letter is right if it stands opposite the same letter in the alignment with the fewest edits; an extra letter is wrong.

| Eight columns of PHerc. Paris. 4 (-1, -3, -4, -9, -10, -11, -14, -15; 1,379 known letters), pictures improved with `sharpen` and `blend` | Shown | Right (95% interval over lines) |
|---|---|---|
| probability 0.4 or more, what the draft shows | 44.4% (612) | 83.5% (511; 79.5 to 87.0) |
| probability 0.5 or more, dark green | 33.4% | 88.3% (84.2 to 91.8) |
| only the lines that `label` places firmly, 0.4 or more | 52.2% | 84.6% (80.8 to 88.4) |

With the letters of each line of the edition shuffled, 37.6% count as right. A further 116 letters stand where the editors read none, so nobody can judge them. The columns differ much:

| Column | Known letters | Shown | Right |
|---|---|---|---|
| -14 | 110 | 79 | 66 |
| -11 | 181 | 105 | 80 |
| -9 | 181 | 88 | 75 |
| -10 | 230 | 102 | 94 |
| -4 | 237 | 96 | 80 |
| -15 | 123 | 48 | 38 |
| -3 | 229 | 87 | 71 |
| -1 | 88 | 7 | 7 |

*What "kept from the reader" means.* The letter reader was not taught on these columns and the limits of `read` were not set on them. Of the three ink models, each surface was done with one that was not taught on its columns; between them they saw -3, -4, -10, -14 and -15. Most of these columns had also served in our earlier tests. On -1, -9 and -11, which no ink model saw, it is 200 shown and 162 right (81%) of 450.

*What is left out.* A column can only be compared where `label` can place it. Here that leaves out column -16 (8 known letters). A column that stands on two surfaces counts once, where more of its lines stand firmly.

**What each picture gives (partly a test).** `python tests/reading.py work/ sharp`, `joined` and `single` repeat rows 4, 3 and 1; the sharpened pictures ship in `data/sharpened/`.

| Pictures | Columns placed, known letters | Shown | Right (95% interval over lines) | At 0.5 or more |
|---|---|---|---|---|
| 2.4 µm as published | 5; 894 | 25.3% | 84.1% (78.2 to 89.3) | 16.7%, 91.3% right |
| 2.4 µm, sharpened | 7; 1,198 | 36.3% | 79.5% (74.5 to 83.9) | 26.3%, 87.3% right |
| 2.4 and 1.129 µm joined | 6; 1,026 | 33.2% | 84.8% (79.9 to 89.3) | 23.7%, 92.2% right |
| 2.4 µm sharpened, then joined with 1.129 µm | 8; 1,379 | 44.4% | 83.5% (79.5 to 87.0) | 33.4%, 88.3% right |

The second row was a test: at least 20% more right letters than the first row, and at least 85% of the shown ones right. It gave about 80% more, but the second mark was **missed**. The last row is a check made after it, with no mark set beforehand. A review then found that our script left out some of the shown letters; the numbers here are those of the corrected count, which are 1 to 4 points lower. Nine sharpened pictures mirrored show no letter (highest 3.9, limit 5).

*Finding texts on the same pictures (check).* Among 1 million letters of Herculaneum papyri `find` names 10 of the 12 untaught columns (-2, -3, -5, -4, -14, -10, -13, -1, -11 and -15, at 100.9 to 10.0 above chance, so -15 stands just at the limit; not -9 and -16). The best other text reaches 4.7. Without `sharpen` it was 7 and 6.1.

**The tests on the way there.** Rules were written first, for lines that `label` places firmly and before the check of the reading direction was added.

| Test | Needed | Result |
|---|---|---|
| T. Eight untaught columns of PHerc. Paris. 4, each row read once | 85% right, 30% shown | 88.3% right (84.5 to 91.9), 38% shown: **passed** |
| T2. PHerc. 1667, columns 15 to 20, each with an earlier reader that had skipped the column | the same | 96.0% right, 26% shown: **missed** |
| T3. The same, each row read nine times (a little higher, lower, narrower, wider) and averaged | the same, and 93% right at the higher limit | 96.6% right (94.3 to 98.5), 30.4% shown; 97.4% at the higher limit: **passed**, just |
| T4. The columns of T again, read nine times | the same, and 5 points more letters | 87.0% right, 47% shown; but 91.7% at the higher limit: **missed** |
| M. 28 pictures as they are and mirrored; the limit was set on other pictures | on mirrored ones at most 1% as many letters | 3,037 letters and 0: **passed** |

- With the letters of each line of the edition shuffled, about 40% count as right by this way of counting. That is what chance reaches.
- The letter model adds little: in test T the same number of letters chosen by the reader alone was 84.8% right. Letter counts from 170 million letters of Greek did no better than those from 1 million letters of Herculaneum papyri.
- *Two scans (check, each row read once):* where the 2.4 and the 1.129 µm picture, read apart, both show a letter in the same place, it is the same letter in 703 of 758 cases (known columns 293 of 320, wide surfaces 410 of 438). On untaught columns with a known text, 53 of the 55 letters they agree on are right.
- *Words:* a separate attempt to name whole words missed its mark three times (10 words were needed). Of the 17 words it named, 14 were right.
- The ink pictures come from the organisers' model, which has probably trained on labels of some of these surfaces. On other surfaces the hit rate may be lower.

## The whole loop on a second scroll

A reader of the earlier kind that had never seen PHerc. 1667 searched all its 19 pictures. It found columns 17, 18 and 19 (18, 48 and 32 above chance) and no wrong text. Four were needed: **failed by one**.

It was then taught on the 22 lines that the tool had placed in those three columns, and read five other columns, whose lines had been boxed by hand. Before, it read 38.6% of the 577 letters, after 48.0% (+9.4 points, 95% interval 6.3 to 12.5; 3 were needed): **passed**. It was better on all five.

It searched again. Column 20 was new; columns 11, 15 and 16 came first in their pictures but stayed under the limit. Three new ones were needed: **failed**. The best wrong text reached 5.3.

## Unread surfaces

We searched public ink pictures of 14 Herculaneum pieces for texts that survive elsewhere: PHerc. Paris. 4, 1667, 139, 172, 814, 9B, 841, 500P2, 1447, 211, 306B, 343, 343P and 800. That was about 65,000 overlapping searches against 136 published Herculaneum papyri, on the pictures without `sharpen`. The readable windows in the unread parts of PHerc. Paris. 4 were also searched against 37 million letters of early Greek, and the clearest against 170 million. **No surviving text was found in an unread part.**

The same search named published columns of PHerc. Paris. 4 rightly and passed no wrong name.

A miss says little. Most Herculaneum works are lost, so the text may be in no library. The pictures may also be too weak: single windows on published columns were named in 83 of 117 cases where they read like Greek at 20 points or more, but in 9 of 75 at 10 to 15, and few unread windows reach 20. Some of those columns had taught the reader. On PHerc. 139, 172, 814 and the small pieces the readers see no more Greek than on mirrored pictures; on 343, 343P and 800 they found too few letters to search at all.

What this does not show:

- All columns above had been read by experts before. Nothing new has been identified.
- The ink pictures come from the organisers' model. Ink labels are published for at least six of the 11 PHerc. Paris. 4 segments used, so that model has probably trained on them.
- A text that is not in the library cannot be found, and most Herculaneum books are lost.
