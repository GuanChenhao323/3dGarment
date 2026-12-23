# S97. Most missed seam types are shared across the five readers

[Protocol](reader-overlap.md) · [Upper bounds](../reports/reader_overlap.csv) · [Overlapping errors](../reports/reader_overlap_errors.csv) · [Paired gains](../reports/reader_overlap_pairs.csv)

**Even knowing which of the five readers to choose for each image adds no full numerical match to the first generated outputs.** The reference can select Direct, Pooled, Type, Tree or Three from [S96](role-tree-results.md). It cannot change a panel, a stitch partner or a predicted value. Direct already covers every numerical success available in that union on both Flat and Star.

## How much can selection recover?

Each entry counts complete sets of types, then directed operations, then numerical requests. Flat and Star are the original generated first layouts. Their scores allow an anonymous correspondence with consistent cyclic boundaries. On supplied layouts the intended edges are available, so we can also select the best whole command separately at each seam. This last diagnostic uses strict identities and cannot be carried over to generated layouts with ambiguous correspondences.

| Input | Direct | Tree | Best whole list | Best per seam |
|---|---:|---:|---:|---:|
| Flat, all 500 | 148 / 136 / 75 | 146 / 132 / 74 | 149 / 137 / 75 | — |
| Star, all 500 | 147 / 135 / 71 | 145 / 130 / 70 | 149 / 137 / 71 | — |
| Supplied, all 500 | 305 / 281 / 135 | 303 / 271 / 132 | 316 / 290 / 136 | 319 / 291 / 136 |
| Supplied, 111 unfamiliar contours | 34 / 32 / 12 | 32 / 29 / 11 | 36 / 34 / 12 | 37 / 34 / 12 |
| Supplied, 42 unfamiliar graphs | 8 / 6 / 2 | 7 / 5 / 1 | 9 / 7 / 2 | 9 / 7 / 2 |

On the 42 unfamiliar graphs, the per-seam choice restores only two of Tree's 35 type failures. Each of the remaining 33 designs contains at least one specific seam where all five readers missed the type. The failing seams can differ between designs. Even on the entire population, switching from whole lists to per-seam selection buys three additional type-complete designs and no additional numerical successes. These bounds apply only to the tested outputs.

## Why one confusion is insufficient

With the supplied 42 layouts Tree misclassified at least one ease seam as a gather on 17 designs. Eleven of those also had a false slack call on an equal seam. Only three of the 17 had no other kind of type error. Correcting every ease-to-gather error alone would therefore raise Tree's type count from seven to ten at most. Direct had 17 affected designs, ten with a false slack call, and four recoverable by that single correction. On all 500 inputs, 49 of Tree's 197 type failures could be corrected that way.

The error table's mask columns identify the **true** classes with any missed type in a design. Add 1 for equality, 2 for ease and 4 for gathering. Mask 0 means all types are correct. The eight bins are disjoint. A type correction alone need not fix a direction or value.

Both predeclared stopping conditions hold. We stop selecting among these readers. The next informative comparison should change the predictive evidence for the shared misses. In particular, all five variants reused the same image kernel and local boundary context. Before testing another decoder, check whether more detailed spatial evidence than the pooled descriptors can discriminate the operations. Preserve both the generated and supplied conditions and track errors introduced on previously correct equal seams.

## Reproduction

Use the [S96 grades](role-tree-results.md#reproduction). The audit checks the sealed receipt, protocol, per-case hashes and identity scores. It reads no training records or raw validation images. For a fresh run use `--first`, then no flag. Replay with

```bash
"${cpu[@]}" "$s/reader_overlap.py" "$star" --published
```
