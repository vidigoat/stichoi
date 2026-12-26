# Files of Stichoi

## Transcription files

EpiDoc files (`.xml`) of an edition by columns and lines, such as `examples/PHercParis4.xml`, work as they are: restored letters count as unknown, and of several readings the first counts. Otherwise a text file, one line of papyrus per line, in the usual editor's marks:

```
# col 6
καὶ τὸ μὲν οὖν
[περὶ] τ̣ῶν θε̣[ῶν]
  ̣  ̣ειναι

ἀλλ..ὅτι
```

`# name` starts a column; `--columns` of `teach` wants that name exactly. `[letters]` are restored: they keep their place but do not count as read. A dotted letter counts as read. A lone underdot, or a dot inside a word, is an unread letter; a single dot after a word is a full stop. A blank line inside a column is a lost line. Accents and spaces do not matter.

## What `label` writes

| File | Contents |
|---|---|
| `*-COLUMN.jpg` | the picture with the text under its letters, coloured as above. **Look at this first** |
| `*-letters.csv` | one row per letter, see below |
| `*-inklabels.png`, `*-mask.png` | the picture's own ink inside the trusted letters, and the area they cover, 0 or 255. The ink is what the ink model already drew: the text only chooses the places |
| `*-summary.json` | counts and support for each column |

| Field | Meaning |
|---|---|
| `column`, `line`, `letter_in_line`, `letter` | place in the transcription, counted from 1; an empty `letter` is unread |
| `reader_sees` | another letter, if both neighbours stand where the text says and the reader surely sees exactly one letter between them, but not the one of the text. Check the transcription there |
| `sure` | 1 if the place is trusted. On faint columns about 1 trusted letter in 10 is still wrong, perhaps more |
| `x`, `y`, `w`, `h` | centre and size on the picture, in pixels |
| `scan_x`, `scan_y`, `scan_z` | voxel in the volume that the mesh was made on; empty where the mesh has a hole |
| `seen` | how surely the reader sees this letter there, 0 to 1 |
| `line_support` | how far the line stands above the other lines |
| `shape_rank` | how well the ink fits the scribe's own shape of this letter; 1 means better than all his other letters |

## What `read` writes

| File | Contents |
|---|---|
| `*-draft.txt` | the draft, block by block; a dot is a letter that is seen but not likely enough |
| `*-draft.jpg` | the picture with the letters under their ink, dark green from 0.5 on, light green from 0.4 on |
| `*-draft.csv` | every letter: `stretch`, `row`, `place`, the likeliest `letter`, its `probability`, `shown`, `x`, `y`, and with `--mesh` the voxel on the scan |

The `probability` is cautious: on columns not used for teaching or tuning, about 84% of the letters at 0.4 or more were right, and about 88% of those at 0.5 or more.

## Shapes

`--shapes` of `label` also draws the scribe's average letter into the label where the picture shows less than half of a trusted letter. Use it for the eye and for experiments: training on such labels made our small ink model worse.
