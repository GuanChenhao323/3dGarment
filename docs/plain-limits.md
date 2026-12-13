# Which generated drawings can satisfy the reference instructions?

We revisit the frozen [Plain action generator](part-auxiliary.md) on 500 development images. The generator selected one of eight anonymous action streams by mean log probability per action. All drawing and pairing decisions, predicted roles and amounts had already been archived. In this diagnostic the evaluator reveals varying amounts of **privileged reference information** after generation. The interventions estimate where improvement is possible within a particular motion model. They cannot be used as blind generation scores.

## Paired interventions

Use the original geometric matching to transfer reference operations independently of the model's predicted labels. All four arms share the same raw coordinates and sewing graph. Unmatched operations stay as predicted. The projection and all subsequent checks are the same as in the [greedy replay](inverse-gather.md#reference-interventions-on-the-generated-drawing). Reuse the earlier results only when the action path agrees exactly and the drawing and scores replay correctly.

1. **Independent** uses the frozen model output.
2. **Amount** substitutes reference ratios only when both sides agree that the seam is gathered and identify the same donor.
3. **Gather** supplies all matched gather roles and ratios and imposes equality on the other matched seams.
4. **Declared** also restores reference ease allowances.

The [summary](../reports/plain_declarations_500.csv) and [paired contrasts](../reports/plain_declarations_paired_500.csv) retain 15 rejected paths. Whole-design verification requires T2, complete matching, independent directed residuals within 3 mm, passing the cut check and stable rematching. IoU and stitch F1 include zeros for rejected generations. The conditional subgroup in the summary labelled `other` requires complete matching plus at least one reference gather with ratio different from 1.10 after rounding to five decimals.

| Instructions | T2 / 500 | Verified / 500 | Verified on 62 | Violations / 8,980 | New violations | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent | 163 | 106 | 0 | 1,256 | 56 | 0.70410 | 0.71262 |
| Amount | 178 | 116 | 10 | 1,010 | 25 | 0.70443 | 0.71251 |
| Gather | 189 | 122 | 15 | 853 | 0 | 0.70480 | 0.71342 |
| Declared | 191 | 123 | 15 | 846 | 0 | 0.70486 | 0.71371 |

The successive interventions gained ten, six and one verified designs with no losses. All ten gains from substituting amounts occurred among designs that needed a nonmodal gather. Supplying full declarations improved verification by 3.4 percentage points on all images (95% paired design bootstrap interval 1.8 to 5.0). This intervention changes only instructions on previously matched addresses. It cannot recover missing pairs.

On 111 unseen graphs, matched violations fell from 364 to 263 under full declarations. T2 remained at nine and verification at three. No unseen design passed verification with an exact graph. Among 93 unseen graphs requiring a nonmodal gather, ten paths were rejected and 83 drawings lacked complete initial matches. All 62 complete drawings requiring a nonmodal gather had a graph observed during training.

## What the geometric tests establish

The [partition](../reports/plain_limits_500.csv) assigns each design to the first applicable outcome. Its `other` rows use all 303 designs with at least one nonmodal reference gather, determined before checking coverage. Its `complete_other` rows select the 62 with complete initial matching. The count `n` in this file denotes the parent cohort, and `cases` denotes the evaluated subset. The [paired path changes](../reports/plain_limits_paired_500.csv) use common cohorts and never compare two independently selected complete subsets as if they were paired.

Each vertex has a 10 mm Manhattan displacement budget. Sewn edges preserve chord direction and scale uniformly. Straight unstitched edges may turn. The test bounds the displacement of curve interiors using the same conservative support as the solver. The tests apply only within this family.

- **Chord** means at least one operation cannot satisfy the directed tolerance even if its endpoints can move independently, its chord can rotate and interior motion is ignored. Curve length still scales with chord length.
- **Direction** means the relaxed test passed but an isolated seam fails after restoring fixed sewn directions, scale domains and the curve support bound.
- **Joint** means isolated checks pass but a shared solution with closed contours is infeasible at 10 mm. All edge shifts must agree at shared vertices.
- The remaining designs admit a reference solution to the geometric inequalities. We test one minimum-radius witness for clean cutting. This witness need not coincide with the returned soft projection. We classify the actual projection by its first remaining failure in directed residuals, cutting, stable correspondence or T2.

The columns beginning with `joint_` instead ask whether the independent reference constraints and one policy's requests can hold simultaneously. These columns overlap with the partition. A soft solver can leave its own request unsatisfied and still pass the independent check. An infeasible union therefore does not bound independent verification alone.

| First outcome under full declarations | All 500 | Complete, nonmodal 62 |
|---|---:|---:|
| Generation rejected | 15 | 0 |
| Incomplete correspondence | 308 | 0 |
| Isolated chord bound | 42 | 36 |
| Additional fixed-direction bound | 2 | 2 |
| Shared vertices and closure | 4 | 3 |
| Residual after actual projection | 5 | 5 |
| Cut failure after projection | 1 | 1 |
| Rematching or T2 alone | 0 | 0 |
| Verified | 123 | 15 |

Among the 62, all 38 fixed-direction isolated failures involved a gather. Two also involved an ordinary operation. Of the 21 geometrically feasible cases, 18 had a clean minimum-radius witness. Three of these 18 failed on residuals in the actual soft projection. The clean witness is a reason to investigate projection, but its independent rematching and T2 are untested. A further two residual failures and one cut failure had no clean minimum-radius witness in this run. These outcomes leave other feasible geometries unresolved.

Only one of 62 designs could satisfy both the predicted and reference requirements simultaneously. Replacing correct donors' amounts raised this count to 15. Giving all correct gather decisions raised it to 21. Thus the same group contains incompatible predictions and raw geometries beyond the reach of the solver. Increasing the weight of a conflicting prediction would not address either issue.

The Plain and greedy paths agreed on 221 inputs. Across 500 designs Plain gained 18 complete correspondences and lost eight, reaching 177. Among 303 nonmodal designs, complete matches rose from 57 to 62 (11 gains, six losses). Reference feasibility stayed at 21 with six gains and six losses. Verification under declared rules rose from 12 to 15 with five gains and two losses. Both blind models verified zero in this group.

## Could another candidate have supplied the missing stitches?

We audited every Plain beam after observing zero complete matches in the 93 unseen graphs with nonmodal gathers. This is an exploratory diagnosis. The frozen model generated up to eight candidates per image. The reference is only used to measure coverage and to avoid drawing paths that cannot possibly match. We check equal positive stitch count, then the multiset of degrees on sewn panels, then undirected multigraph isomorphism including loops and parallel links. Unstitched panels are ignored here because complete stitch correspondence does not require every panel to match. The multigraph deliberately ignores edge positions, cyclic order and flip.

On unseen inputs, for every alternative that passes this last necessary condition, we draw the actual geometry and score it using the frozen independent head, initial matching and cut and rematch checks. We reuse the selected result, including its failures. A complete alternative also undergoes the full declaration replay and geometric bound. Each [coverage](../reports/plain_beam_500.csv) entry counts designs with at least one qualifying path, with each metric optimized separately. The selected rows are obtained from the blind mean score. The any rows are not a deployable selection policy. We evaluate only the structural conditions on the full 500 and the remaining checks on the 111 unseen graphs and nested subsets.

| Group | Choice | Finished path | Stitch count | Degrees | Multigraph | Complete | Reference feasible | Verified | Verified with declarations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 500 | Selected | 485 | 287 | 280 | 275 | 177 | 129 | 106 | 123 |
| All 500 | Any | 485 | 366 | 349 | 341 | — | — | — | — |
| Unseen 111 | Selected | 100 | 17 | 12 | 10 | 3 | 3 | 3 | 3 |
| Unseen 111 | Any | 100 | 38 | 29 | 27 | 8 | 7 | 5 | 6 |
| Unseen nonmodal 93 | Selected | 83 | 10 | 5 | 3 | 0 | 0 | 0 | 0 |
| Unseen nonmodal 93 | Any | 83 | 29 | 20 | 18 | 3 | 2 | 0 | 1 |
| New oriented order 62 | Selected | 54 | 4 | 2 | 2 | 1 | 1 | 1 | 1 |
| New oriented order 62 | Any | 54 | 9 | 5 | 5 | 1 | 1 | 1 | 1 |

There were 800 finished paths for the unseen inputs. We drew and checked 88 additional paths compatible with the reference multigraph. Even a perfect selector within these lists could add at most two verified designs under the predicted instructions. Among the 93 unseen nonmodal inputs the beam had no output on ten and no correct stitch count on another 54. Eleven more lacked a matching panel multigraph. Of 18 with compatible wiring, only three had a candidate with complete geometric correspondence. This is a limitation of the frozen search and drawing procedure. It does not prove a limit on other generators.

### Related approaches and information access

[Wang et al.](https://arxiv.org/html/2607.21213v1) infer a panel graph and then seam correspondences from supplied 2D panel geometry. They can use the entire panel set to estimate connectivity. In our image-only setting the set itself must be generated. [SewFusion](https://arxiv.org/html/2609.23548v1) separates discrete topology from panel geometry and studies exposure to predicted topology during training. Its use of stitch tags motivates keeping action coverage separate from performance after drawing. Neither paper's reported accuracy is a matched baseline for this study. We have not reproduced either implementation.

## Reproduction

Use the server setup and archives from [the action study](part-auxiliary.md#reproduction) and the [greedy replay](inverse-gather.md#reproduction). Keep the per-design data and all paths below the private home directory. The first eight records must agree with the full run. Two low-priority CPU workers operate on archived drawings with one numerical thread each.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W="$V/declared_plain"
for flag in --first ""; do
  "${py[@]}" scripts/replay_part_plain.py "$PAIR" "$REF" "$V/draw" "$V/grade" "$V/audit" "$I/replay" "$W/replay" --workers 2 $flag
  "${py[@]}" scripts/audit_plain_limits.py "$Rcv/full/draw" "$Rcv/full/grade" "$V/draw" "$V/grade" "$I/replay" "$W/replay" "$W/limits" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_plain_beam.py "${args[@]}" "$Rcv/full/fit" "$A/full/pred" "$PAIR" "$REF" "$A/full/grade" "$V/draw" "$W/replay" "$W/beam" $flag
done
```

The beam smoke check uses the first eight **unseen** designs at their original indices. The full run checks the entire frozen order. Each archive keeps the protocol, input hashes, private case files, aggregate CSVs and completion seals. The prior study uses `A` for the parent folder and `V` for verification.
