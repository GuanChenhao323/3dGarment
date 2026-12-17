# How much does the drawing model gain from a correct sewing plan?

The [registered diagnostic](exact-witness.md) supplies the correct discrete structure to a frozen image-conditioned model. Its inputs include the order of the boundary edges, every sewing partner and the orientation flags. It still generates all vertices, curve types, curve parameters and instructions. This intervention measures drawing performance conditional on a plan. The [paired 8B image study](paired8-results.md) tests autonomous generation with a different model.

## A matched comparison on 84 development images

The novel set contains all 42 targets whose panel multigraph was absent from training. A one-to-one assignment to 42 of the 458 familiar targets minimizes the total absolute difference in panel counts plus stitch counts. Only 13 pairs match both counts. Summed absolute differences were 76 panels and 126 stitches. These groups can differ in complexity. Familiarity was measured at the panel graph level, so the complete signed contour of a familiar graph can still be new.

| Group and plan | Exact plan | Complete initial match | Verified | Own rules met | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Novel, autonomous | 4 | 0 | 0 | 35 | 0 | 19 | .645 | .541 |
| Novel, Witness | 40 | 5 | 1 | 34 | 1 | 21 | .660 | .691 |
| Novel, Direct | 42 | 5 | 1 | 36 | 1 | 22 | .696 | .706 |
| Novel, Shift | 42 | 0 | 0 | 38 | 0 | 27 | .474 | .386 |
| Novel, Direct with declarations | 42 | 5 | 1 | 2 | 1 | 22 | .694 | .743 |
| Familiar, autonomous | 4 | 1 | 0 | 33 | 0 | 18 | .677 | .661 |
| Familiar, Direct | 42 | 3 | 0 | 36 | 0 | 19 | .702 | .711 |
| Familiar, Shift | 42 | 0 | 0 | 38 | 0 | 24 | .526 | .436 |
| Familiar, Direct with declarations | 42 | 3 | 0 | 3 | 0 | 19 | .699 | .713 |

All [rows](../reports/witness_scores.csv) use 42 designs. The autonomous control uses Joint with Separate instructions. Witness reuses the one saved [reference-guided vocabulary solution](local-recombination-results.md) wherever available. Two missing solutions count as failures with zero fidelity. All 40 available action streams were identical to Direct. Witness and Direct therefore supply one observation per shared image. The lower aggregate fidelity for Witness follows from the two missing streams. Direct uses sorted reference names for serialization, which can convey order even after names are removed.

Replacing the image with the following development image while preserving the exact plan lost all five complete matches on novel designs and all three on familiar designs. Aligned inputs thus helped the drawing stage. In the [matched comparison](../reports/witness_pairs.csv) the novel side alone recovered five complete matches, the familiar side alone three. Those are small, disjoint counts. This study provides little basis for attributing the failure specifically to novelty.

The declaration control changes the final requests on the exact Direct starting geometry. It receives independent declarations at **geometrically matched** addresses and equality on the remainder. It cannot restore missing initial matches. On novel plans it reduced the count of directed reference failures from 267 to 165, including 116 fixes and no new violations measured against its own starting point. The learned projection fixed 14 and introduced none. Both started with 281. Neither changed the single verified success relative to the other. One cut failure was repaired and one introduced when switching projections.

## Replay

Start with the private paths from [Typed](typed-links-results.md#replay) and [redrawing](redraw-replay.md#structural-inputs-and-independent-scoring). Reuse the frozen [full inventory](full-incidence-results.md), [recombination](local-recombination-results.md) and [Typed construction](typed-construction-results.md) outputs. Use one numerical thread. Run the first block only on fresh outputs. It tests two pairs before running all 42 and checks exact pilot replay. Keep every per-image file on the server.

```bash
set -e
export CUDA_VISIBLE_DEVICES=""
twice scripts/draw_exact_witness.py "${d[@]}" "${heads[@]}" "$star" "$paired" "$refs"
twice scripts/grade_exact_witness.py "$star" "$paired" "$refs"
twice scripts/witness_obstructions.py "$star" "$paired" "$refs"
```

Verify an existing study and render the development paper from the published aggregate rows. The paper builder uses ReportLab 4.4.9.

```bash
nice -n19 "$py" -B scripts/grade_exact_witness.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/witness_obstructions.py "$star" "$paired" "$refs" --published
python -B -m pytest -q -p no:cacheprovider tests/test_published_witness.py
python -B scripts/build_seam_paper.py output/pdf/Freeform_Seam_Programs.pdf
```

## What if correspondence could be chosen favorably?

Of 37 incomplete novel Direct drawings, 32 required a higher panel cost, one admitted a tie and four reached the 20,000-isomorphism limit. The [separate signed test](witness-obstructions.md) has no such enumeration cap. It preserves all successors, partners and flips. On 34 of these 37 drawings at least one seam failed the relaxed 10 mm endpoint bound under every map. The corresponding count was 33 of 39 incomplete familiar controls. No incomplete novel Direct drawing had even one signed correspondence recovering the complete program. The original Separate reader lacks ease, required on 23 of the 42 novel and 22 of the 42 familiar designs.

[Minimum seam counts](../reports/witness_minimum.csv) across 2,194 novel Direct stitches were 282 family errors, 304 family or side errors, 581 errors including the requested amount, 215 endpoint exclusions, and 528 failed achieved lengths. The minimum number with either a request error or an endpoint exclusion on one map was 581. With achieved length error replacing exclusion the minimum was 595. More than one map can attain an optimum. These are different tests from the 1,566 geometric matches on which independent directed errors were measured.

Let R(m) and E(m) be sets of wrong requests and endpoint exclusions on map m. The minimum of the union size is bounded below by the minimum size of R. Equality of the sums over designs implies equality on every design because the differences are nonnegative. On any minimizer of the union, R must then also be minimal and E a subset of R. This is an existence result. It leaves open whether the predicted request caused the exclusion. To test that possibility, change the rule used before contour closure and hold the original predicted vectors fixed.
