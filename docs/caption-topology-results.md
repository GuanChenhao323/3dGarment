# Descriptions improve exact contour recovery on familiar structures

The [registered comparison](caption-topology.md) did not meet either criterion for changing the generator. A benefit appears on one secondary endpoint. The aligned model correctly recovered the signed cyclic contour structure on 206 designs, 29 more than the image-only model. This metric includes the number and arrangement of unsewn edges. It does not measure their shape.

## Fixed evaluation on 500 development images

| Input policy | Valid | Both counts | Panel multigraph | Signed order | Signed contour | Graph on 42 novel | Graph on 31 outside the earlier pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint, image only | 500 | 325 | 316 | 301 | 177 | 6 | 0 |
| Caption, aligned | 500 | 339 | 326 | 316 | 206 | 5 | 2 |
| Shuffled during training | 500 | 303 | 298 | 283 | 164 | 4 | 0 |
| Shift at inference | 500 | 256 | 250 | 238 | 144 | 2 | 1 |

The project split is fixed. Only 337 designs have a nonzero description, including 23 of the 42. We used the existing [filtered GCD-MM vectors](amount-text.md). The 112 early ranks were never queried in the description study. The other 51 missing descriptions are zero as well. The additional 786,432 input weights in Caption and Shuffled are initialized to zero. Both models have 2,003,498 learned parameters. Shift uses Caption's final weights. Joint has 1,217,066. The two new fits used the original 10,000 image rows, 18 epoch orders and one CPU thread. All 500 attempts remain in the totals. [Counts](../reports/caption_topology_scores.csv) · [Paired comparisons](../reports/caption_topology_pairs.csv) · [Decisions](../reports/caption_topology_gate.csv)

* **Panel graph.** Caption gained 51 and lost 41 versus Joint. The difference of +2.0 percentage points has a paired design interval of [−1.8, +5.8] and a signed contour group interval of [−1.56, +5.61]. Of the ten net gains, five occur among the 337 with descriptions. The remaining five occur on zero text inputs. Updated image weights alone can change the result.
* **Exact structure.** Caption gained 64 and lost 35. The +5.8 point difference has intervals of [+2.0, +9.6] and [+1.92, +10.10] respectively. On the 337 with text, the change is 125 to 151, gaining 52 and losing 26. Shifting those descriptions reduces 151 to 89. The same shift leaves every logit and plan unchanged on all 163 zero inputs.
* **Generalization.** On the 111 unseen signed contours, graph agreement falls from 37 to 30, while exact matches go from six to eight. On 42 unseen panel graphs, Caption gains two correct graphs and loses three. Both gains are outside the earlier candidate pool.

The image and text can convey complementary information, but the drop under contradictory descriptions does not quantify useful information by itself. The image-only baseline has fewer parameters and the provenance of the descriptions does not rule out program-derived information. Intervals use 10,000 paired resamples, seed 1212, with no adjustment across comparisons or allowance for training variability. The study supplies no evidence about execution on these new plans. We did not advance this variant to drawing or the reserved evaluation.

## Which differences account for the 29 extra exact matches?

A [post hoc breakdown](../reports/caption_turnover.csv) counts each exact gain or loss once. On a gain, find the first test failed by Joint. On a loss, find the first test failed by Caption. Each successive test includes the preceding conditions. An early failure does not rule out a later difference.

| First failed test in the inexact plan | Exact gains | Exact losses | Net |
|---|---:|---:|---:|
| Panel or stitch count | 32 | 21 | +11 |
| Panel connections including multiplicity | 2 | 0 | +2 |
| Cyclic order of sewn edges | 0 | 0 | 0 |
| Relative sewing direction | 2 | 1 | +1 |
| Position of unsewn runs | 0 | 0 | 0 |
| Subdivision of unsewn runs | 28 | 13 | +15 |

Thus 15 of the net 29 are changes in free subdivision after matching all coarser structure, even though the geometry of those free edges is unknown. This is a decomposition of transitions into and out of exact matches. The overall graph metric also counts transitions where both plans fail exact matching. Of the +29, familiar signed contours account for +27 (171 to 198) and unseen contours for +2 (six to eight).

Repeating the test with [reconstructed native seam directions and inventory](replay-sewn-inventory-results.md) changes the exact counts from 152 to 174. On the same original 111 unseen contours, the comparison now goes from five to four. On the 337 with descriptions, incidence changes from 216 to 215 and exact recovery from 107 to 131. None of those sensitivity checks establishes the contents of unavailable raw source files. This pattern favors studying how image evidence supports a particular connection separately from how a decoder reconstructs familiar edge subdivisions.

## Reproduction

Use the [private development paths](port-balance-results.md#reproduction). Set words to the output directory of the earlier [text encoder](amount-text.md#replay), including both training vocabulary receipts. Do not download or copy any dataset. Use the frozen development archives with fresh output locations and one CPU thread. Independent assessment needs the saved regional strata, and the final sensitivity check also requires the existing native audit and private harvest cache. The grader uses caption_topology_grade_v2 to keep the original candidate pool's missing tag separate from missing text.

```bash
for flag in --first ""; do
    python -B scripts/train_caption_topology.py "$features" "$data" "$serial" "$plain" "$paired" "$words" "$root" $flag
done
for flag in --first ""; do
    python -B scripts/decode_caption_topology.py "$features" "$data" "$serial" "$plain" "$words" "$root" $flag
done
for script in grade_caption_topology audit_caption_changes; do
    for flag in --first "" --published; do
        python -B "scripts/$script.py" "$root" "$paired" "$refs" $flag
    done
done
```

The final audit pins the published inference and scoring receipts. A newly serialized training checkpoint can have a different file hash even when numerical predictions match. Compare the case-level plans before changing any pin for a new study.
