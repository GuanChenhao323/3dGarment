# Four alternatives cover more graphs than garments

[Registered comparison](four-free-plans.md) · [Scores](../reports/fourfree_scores.csv) · [Paired changes](../reports/fourfree_pairs.csv) · [All paths](../reports/fourfree_paths.csv) · [First failure](../reports/fourfree_causes.csv)

## What the candidate list can achieve

We held the [four previously generated plans](length-before-links-results.md) fixed and applied the same Free drawing model, Separate operations, closure and projection to each eligible plan. For each metric we used the reference to select a successful plan if one existed. Each cell is a separate ceiling. Different columns may select different drawings for the same design.

| Available plans | Panel multigraph | Signed contour | Complete stitches | Verified | Recovered program | Joint | Exact contour and joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| First of four | 316 | 177 | 184 | 115 | 61 | 60 | 46 |
| First two | 348 | 195 | 198 | 120 | 63 | 61 | 46 |
| First three | 357 | 201 | 202 | 121 | 64 | 62 | 47 |
| All four | 375 | 209 | 207 | 124 | 65 | 63 | 47 |

The denominator is 500 development designs. Among 184 first plans with an incorrect panel multigraph, 59 lists contain the correct graph. Within these 59 lists, 15 contain a complete correspondence, six a verification and two a joint success. Among the 132 first plans with the right graph but incomplete correspondence, alternatives added eight complete matches, two verifications and one joint pass. Of 69 complete but unverified first drawings, one had an alternative verification and none gained joint success.

**A structural opportunity does not guarantee a usable drawing.** Of the 80 alternative plans with correct panel multigraphs, 17 had complete correspondence and six verified. Restricting to the 44 alternatives with an exact signed contour, 12 achieved complete correspondence and four verified. The two counts of six above use different units. One counts designs with at least one verified alternative, the other counts individual verified plans with the correct graph.

## Transfer to unseen structures

On 111 training-unseen signed contours, the multigraph ceiling increased from 37 to 54 and complete matches from 10 to 12. Verification stayed at seven and joint success at four. Within this set, on the 42 training-novel multigraphs the lists covered 14 correct graphs versus six at rank one. **One** design obtained a complete stitch match, with residuals above tolerance. No design verified. The 16 correct-graph proposals on these 14 targets included six exact contours. None of those six matched all stitches geometrically. Training novelty does not establish novelty relative to the component library.

## Frozen selectors

Each selector here chooses a plan before drawing. The operations actually executed are always the predictions of Separate. In particular, Equal in this table ranks proposals by an equality-based score. It does not replace commands on the selected drawing.

| Selection rule | Complete | Verified | Verified gains / losses | Joint | Joint gains / losses |
|---|---:|---:|---:|---:|---:|
| Joint planner at rank one | 184 | 115 | 0 / 0 | 60 | 0 / 0 |
| Declared | 186 | 117 | 3 / 1 | 60 | 0 / 0 |
| Measured | 184 | 116 | 3 / 2 | 59 | 0 / 1 |
| Equal | 187 | 117 | 3 / 1 | 60 | 0 / 0 |
| Shifted image for lengths | 185 | 115 | 1 / 1 | 60 | 0 / 0 |

No selector gained a joint pass. The reference ceiling gained three joint designs and no unseen verifications. Both fell short of the registered thresholds of five and two. Do not prioritize reranking this list. The ceiling is specific to these proposals, the current vectors and the current executable requests.

## Reproduction

Use the [material-choice inputs](material-choice-results.md#reproduction) and the four-plan archives from the [length-before-links study](length-before-links-results.md#reproduction). The signed fit is the same full Separate fit bound to the original conditional drawings. Substitute the correct local directory for `signed`.

```bash
four=("${common[@]}" "$receiver/full" "$vectors/full" "$signed/full" "$root")
for flag in --first ""; do
  nice -n19 "$py" -B scripts/draw_four_free.py "${four[@]}" ${flag}
done
for flag in --first ""; do
  nice -n19 "$py" -B scripts/grade_four_free.py "$root" "$paired" "$refs" ${flag}
done
```

There are 2,000 structural proposals for **500** images. These are distinct from the reserved evaluation of 2,000 images. All 500 first outcomes were retained. Of the other 1,500 proposals, 835 had a different number of stitches from the target and cannot pass complete correspondence by definition. They count as failures for every endpoint requiring it. Among the other 665, 18 reused archived drawings and 647 were newly drawn. All 665 were valid. This shortcut uses reference counts for evaluation. It does not support estimating T2 alone, IoU, cutting failure rates across the full list or the cost of autonomous generation.

The pilot and full receipts for drawing begin with `582177e7` and `bc6875d8`, for scoring with `ce5b025b` and `ba3d921e`. Run each stage with `--published` to verify archived drawings and rebuild the tables. Use `--recompute` on the grader to repeat the independent assignments for alternative drawings and the first pilot drawings.
