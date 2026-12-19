# Other seam lengths improve some tight estimates but recover no new programs at 3 mm

[Protocol](conditional-stitch-lengths.md) · [Independent scores](../reports/conditional_lengths.csv) · [Support and opportunities](../reports/conditional_lengths_support.csv)

We matched the 77,669 directed training rows back to their source designs. A drawing supplies both the operation on a stitch and the lengths we observe at other directed joins. The latter change the training weights on the first stitch. Each join still selects its own number. A permutation control preserves which training patterns have each combination of stitches. All choices were sealed before using references.

| Drawing and reader | Eligible / directed | Changed | 2 mm full, Contour → conditional | 3 mm full | 3 mm matched hits, gained / lost |
|---|---:|---:|---:|---:|---:|
| Geometry, Continued | 1,924 / 2,877 | 546 | 73 → 75 | 77 → 77 | 8 / 5 |
| Program, Emitted | 1,950 / 2,897 | 560 | 68 → 70 | 72 → 72 | 11 / 11 |

The 2 mm gains had no losses. At 3 mm there were no changed whole-program outcomes at all. Applying the same weighting to lookup roles also retained exactly the same outcomes (75 and 69). Permuting the evidence lost one complete program on each of the four comparisons at 3 mm relative to Contour. A matched hit is a correct individual instruction on an initially matched stitch. The interval columns use 10,000 paired design resamples and express changes in millionths of programs or stitches per design, as appropriate.

Among the [13 and 10 numerical opportunities](masked-seam-results.md#can-a-training-number-be-executed), conditional weighting changed three estimates at the design level in each group. Even allowing the reference to choose per stitch between Contour, conditional and shuffled recovered zero and one full sets. The latter was already correct before projection. The numerical screen failed, so we did not run a geometric comparison. Each arm contains 500 inputs. This experiment leaves the generated geometry and matching unchanged.

## Reproduction

Use the [frozen inputs and CPU environment](masked-seam-results.md#reproduction-and-checks). The prediction command checks the full training pool and runs the pilot then all inputs, with ranks 1–8 replayed after clearing the alignment cache. Run the grade twice for a fresh study. All outputs remain in the server home directory.

```bash
"${cpu[@]}" scripts/conditional_stitch_lengths.py "$val" "$out"
twice scripts/grade_conditional_lengths.py "$val" "$refs" "$draw" "$look" "$out"
```

Repeat prediction once with `--replay` and grading once with `--published` on the archived study. See the [daily record](../reports/daily/2026-12-20.md) for hashes.
