# S244. Height and the mean window passed on exactly the same 77 fixed drawings

[Protocol](height-execution.md) · [Direct scores](../reports/execution_height_scores.csv) · [Paired effects](../reports/execution_height_pairs.csv) · [Execution reuse](../reports/execution_height_reuse.csv) · [Decision](../reports/execution_height_gate.csv)

## Controlled intervention

The three [placement models](height-routing-results.md) now receive exactly the same generated panel masks and partner choices as the earlier [Typed transfer](typed-transfer-results.md). Each predicts an operation vector restricted to the chosen bundle. The same option and vector always give the same training median for the numerical parameter. Shift intervenes on the local evidence at inference only. Regional uses the same global inputs without the local residual. Typed uses the earlier projected inputs. Mode retrieves the most frequent command vector for this bundle. Equal applies equality to every pair. Raw leaves the generated drawing untouched. For Raw, the old verifier records operation fields under equality as a convention, so they cannot be read as predictions of drafting intent.

Each changed command set starts from the same unprojected drawing. We allowed at most 10 mm L1 movement per vertex. Reuse required identical command vectors on that image and identical saved projections for the score. We checked generated addresses before projection and compared the initial geometric correspondence against the original trace whenever a new solution needed a grade. The independent checker rematches after projection. Joint requires verification, every target instruction correct on the initial map and every emitted instruction satisfied. The 111 unfamiliar contours and 42 unseen graphs are included in the full denominator.

## All 500 images

| Images | Policy | T2 | Strict | Verified | Commands | Joint | Cut failures | IoU | Stitch F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | Height | 116 | 87 | 83 | 94 | 77 | 72 | 0.742389 | 0.769426 |
| 500 | Reverse | 114 | 87 | 83 | 95 | 77 | 71 | 0.742655 | 0.764025 |
| 500 | Mean | 114 | 87 | 83 | 93 | 77 | 74 | 0.743171 | 0.767688 |
| 500 | Shift | 107 | 82 | 77 | 88 | 74 | 72 | 0.741978 | 0.767747 |
| 500 | Regional | 112 | 85 | 81 | 90 | 74 | 72 | 0.743211 | 0.769535 |
| 500 | Mode | 109 | 86 | 84 | 89 | 74 | 72 | 0.742356 | 0.766754 |
| 500 | Typed | 112 | 85 | 80 | 94 | 76 | 72 | 0.742927 | 0.767457 |
| 500 | Equal | 101 | 68 | 66 | 41 | 35 | 76 | 0.740744 | 0.768760 |
| 500 | Raw | 0 | 0 | 0 | — | — | 77 | 0.745398 | 0.769062 |

Every policy used the same 181 complete initial geometric correspondences and 10,138 matched stitches. There were 798 distinct additional solves on 296 images and 798 corresponding new grades. All nine conditions kept all 500 images and had no solver failures. The archived Raw and Equal controls use the same equality requests for the instruction diagnostic but only Equal moves vertices.

**Against lookup.** Height issued 8,645 correct commands on matched stitches compared with 8,452 for Mode. The additional 193 correct instructions comprise 85 equalities, 81 ease requests and 27 gathers in net totals. The number of designs with all instructions correct rose from 89 to 94 (five gains and no losses). Height repaired 4,728 existing seam faults and introduced 86 new faults, compared with 4,651 and 110 under Mode. Nevertheless, independent verification gained four designs and lost five. Joint success gained three and lost none (+0.60 percentage points, 95% intervals 0 to +1.40 by image and 0 to +1.54 by reference contour). The intervals include zero. Neither cutting failures nor mean fidelity deteriorated relative to Mode.

**Against the matched image controls.** Reverse, Mean and Height each verified 83 and passed Joint on 77. Height gained one and lost one Joint pass compared with Reverse. Height and Mean had no discordant Joint outcomes. Shifting the local branch cost three net Joint passes relative to Height, with five gains and two losses favoring the aligned input. The 77 complete named programs in [S243](height-routing-results.md) concern different input drawings and a different criterion. Equal totals across studies do not establish that the designs are the same.

**Unfamiliar structure.** Among 111 unfamiliar contours only six initial drawings had complete geometric matches. None of those 111 passed Joint under Height, Mean, Mode or Equal. None of the 42 new graphs had a complete initial match. Better commands alone cannot restore absent partners on a fixed drawing.

**Decision.** Keep the existing controls. The primary comparison failed the interval criterion, the gains over Mean and Reverse were zero and Height lost one net verification against Mode. The next [independent drawing comparison](height-drawings.md) lets each model change its own stitch graph before generating coordinates.

## Replay

Follow the [S243 environment and fits](height-routing-results.md#replay) and preserve the original neutral and Typed archives. Run in sequence with all private outputs kept on the research server. Add `--published` to full execution and grading for read-only verification.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_execute_height.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_height "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/height_draw/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_height "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/height_draw/all/done.json" |cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_grade_height_execution.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_height_execution "$star" "$paired" "$refs" "$(sha256sum "$star/execute_height/all/done.json" |cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_height_execution_reports.py
```

Use the exact historical weight digest from S243. The paired tables give Height minus each control. Counts named higher and lower are the numbers of images with a positive and negative difference, respectively. IoU and F1 are in parts per million. Both sets of intervals use seed 1212 and 10,000 resamples.

First-eight and full executions begin with `2d24245e` and `c2885549`. Grades begin with `2cea77af` and `ad098004`. The full execution digest is `c288554938185a0ac24576ec5e341d33bef618352c8056f85edb0099b2f8c8bc`.
