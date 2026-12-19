# What changes when both generators receive the same solver?

[Single-adapter protocol](symmetric-execution.md) · [Additional continuation protocol](continued-roles.md) · [Original development study](paired8-results.md)

## Independent generation on 500 images

Geometry and Program each produced one drawing per input, including their own stitch partners. **G** uses Geometry with roles from the training lookup. **P** uses Program with that lookup. **E** reads the roles emitted by Program itself. A role specifies the operation and donor. Direct uses each source's original numbers. Contour estimates them from the training bank using the two generated arc lengths. Tight adds one guarded step targeting 0.99 mm on directed requests under the original 10 mm vertex budget. Every score still uses the independent 3 mm threshold.

We froze the missing Geometry comparison after observing the Program scores. There are 26 rejections for Geometry and 32 for Program. Both remain in the denominators, as do 10 and 11 additional drawings with no matched seam, respectively. No projection failed. We reused the existing Program grades and sealed the 577 additional Geometry projections before grading. The grader checked the original independent assignment and rematched altered patterns. Full denotes agreement with all required commands. Joint requires Full, compliance with the requested seams and independent verification. Cut counts failures.

| Drawing and role source | Numbers | Step | Full | T2 | Verified | Joint | Cut | IoU | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry lookup (G) | Direct | Original | 70 | 109 | 76 | 63 | 28 | .6802 | .6267 |
| Program lookup (P) | Direct | Original | 64 | 104 | 73 | 58 | 30 | .6719 | .6097 |
| Program emitted (E) | Direct | Original | 67 | 108 | 76 | 64 | 38 | .6712 | .6105 |
| Geometry lookup (G) | Contour | Tight | 75 | 115 | 80 | 71 | 37 | .6799 | .6227 |
| Program lookup (P) | Contour | Tight | 69 | 109 | 77 | 64 | 36 | .6716 | .6069 |
| Program emitted (E) | Contour | Tight | 72 | 110 | 78 | 68 | 39 | .6713 | .6082 |

The [full table](../reports/symmetric_scores.csv) includes equal seams and the two intermediate treatments. With direct numbers and Tight, joint counts were 65, 60 and 64 for G, P and E. With Contour and the original projection they were 66, 59 and 63. With Contour and Tight, E repaired 325 matched joins and harmed 96. G repaired 295 and harmed 53. These counts have different matched sets (7,632 for Program and 7,823 for Geometry). We cannot identify a shared physical seam from a difference in the totals.

## Where the three-design difference comes from

The focal contrast uses Contour and Tight. Every difference below is the first condition minus the second. Intervals use the same 10,000 paired design resamples with seed 1212. They describe development uncertainty without correcting for earlier model choices.

| Contrast | Joint gains / losses | Joint difference in points (95% interval) | Verification gains / losses | Verification difference in points (95% interval) |
|---|---:|---:|---:|---:|
| E versus G, full pipelines | 9 / 12 | −0.6 [−2.4, 1.2] | 12 / 14 | −0.4 [−2.4, 1.6] |
| E versus P, same drawing | 4 / 0 | +0.8 [0.2, 1.6] | 1 / 0 | +0.2 [0.0, 0.6] |
| P versus G, same lookup | 7 / 14 | −1.4 [−3.2, 0.4] | 11 / 14 | −0.6 [−2.6, 1.4] |

The within-Program gain of four offsets part of the seven-design deficit under a common lookup. The identity holds on each image. Switching drawings changes both the contour and stitch graph, as well as the evidence supplied to the estimator. The split does not isolate a causal effect of training. E versus G lost five T2 passes net (16 gains and 21 losses), had two more cutting failures, and fell by .008602 IoU and .014501 stitch F1. The registered development gate failed. The [paired estimates](../reports/symmetric_effects.csv) also allow a positive population difference in joint success, so this finding does not establish that lookup is generally better.

| Initial complete match | Designs | Joint G | Joint P | Joint E | Verified G | Verified P | Verified E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both generators | 113 | 63 | 60 | 63 | 70 | 71 | 71 |
| Geometry only | 28 | 8 | 0 | 0 | 10 | 0 | 0 |
| Program only | 13 | 0 | 4 | 5 | 0 | 6 | 7 |
| Neither | 346 | 0 | 0 | 0 | 0 | 0 | 0 |

Among the 113 jointly complete inputs E and G each passed 63 jointly. This equality hides four wins and four losses, obtained by subtracting the five Program-only wins and eight Geometry-only losses from the nine and twelve overall. The net deficit is confined to the two one-sided strata. Selecting just the common 113 would erase it. Initial correspondence depends on the independent matcher, so an incomplete match does not uniquely identify a missing panel or a wrong partner.

None of the **111 previously unseen signed contours** matched completely under either generator. E passed T2 on two and G on three, all without verification. Changing the role or amount alone cannot affect this initial requirement. A signed contour absent from training does not demonstrate a style outside the component library.

## Does the role gain transfer to Geometry drawings?

![Paired role and drawing effects](../paper/symmetric_roles.svg)

In a separate, more expensive diagnostic, **C** uses the Program adapter to continue the Geometry adapter's drawing with the same image. The [original study](paired8-results.md) already compared the direct outputs. Here only the type and donor come from that extra pass. We applied Contour and Tight to all four conditions. We validated all 500 archived continuations against their geometry prefixes. There were 26 rejected generations, 222 identical sets of solver requests and 252 changed requests. Only the latter required new grading. No new image inference was run.

| On the same Geometry drawings | Full | T2 | Verified | Joint | Cut | Repairs | New errors | IoU | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G, lookup | 75 | 115 | 80 | 71 | 37 | 295 | 53 | .6799 | .6227 |
| C, continued | 77 | 116 | 80 | 74 | 39 | 329 | 116 | .6797 | .6238 |

For C versus G, joint success rose by three (four gains, one loss, +0.6 points, 95% interval −0.2 to 1.6). Independent verification was unchanged (one gain and one loss, 0.0 points, −0.6 to 0.6). C had two more cutting failures. It fixed 34 additional matched seams in aggregate but introduced 63 more errors, all counted relative to the raw Geometry drawing. The paired difference between the two role effects, (C − G) − (E − P), was −0.2 points for joint success [−1.2, 0.8] and −0.2 for verification [−0.8, 0.4]. These data do not resolve a difference in role effects between drawings. See [scores](../reports/continued_roles_scores.csv) and [paired effects](../reports/continued_roles_effects.csv).

The [cross-tabulation](../reports/continued_roles_paths.csv) shows that **all four joint gains on each drawing source occurred on designs that already verified under lookup**. They became joint passes because the complete instruction set was recovered. Neither role reader produced a simultaneous gain in instruction recovery and independent verification. The one C joint loss lost both. A [post hoc check of design identities](../reports/continued_roles_overlap.csv) found one common image among the two sets of four joint gains, hence seven unique images. The two verification gains occurred on different images.

## Decision

The additional reader failed its development criterion. We have evidence of improved instruction recovery on some already acceptable drawings. We do not have evidence of a net advantage in independent verification over the equally equipped Geometry baseline. The original held-out protocol stays fixed.

To test a physical consequence of the recovered instructions, the next diagnostic should edit a common receiver on the same starting drawing and compare against an independently specified response. Include unchanged and failed edits, protect unrelated seams and check the displacement budget. Use a rule for selecting edits that does not depend on whether the reader won. The seven images above can illustrate the mechanism only. An editing benefit would still leave the absent initial correspondences on unseen contours unresolved.

## Reproduction

Start from the private development archives and environment in [the Contour instructions](contour-amount-results.md#reproduction-and-checks), including `twice`. Complete the [original Program grades](receiver-reserve-results.md#reproduction) first. `audit` and its sibling `answers` are from the [archived continuation](generated-continuation.md). Each stage checks the first eight before completing all 500. For existing projections and grades run only the checks below the blank line.

```bash
audit="$q/continued_dev_9468483f/audit"
twice scripts/project_geometry_amounts.py "$val" "$draw" "$out"
twice scripts/grade_symmetric_execution.py "$val" "$refs" "$draw" "$look" "$audit" "$out"
twice scripts/project_continued_roles.py "$val" "$draw" "$audit/../answers" "$out"
twice scripts/verify_continued_roles.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/grade_continued_roles.py "$out"

nice -n19 "$py" -B scripts/grade_symmetric_execution.py "$val" "$refs" "$draw" "$look" "$audit" "$out" --published
nice -n19 "$py" -B scripts/grade_continued_roles.py "$out" --published
nice -n19 "$py" -B scripts/check_role_gains.py "$out/continued_cross" | cmp - reports/continued_roles_overlap.csv
nice -n19 "$py" -B -m pytest -q -p no:cacheprovider tests/test_symmetric_execution.py tests/test_continued_roles.py
"$py" -B scripts/plot_symmetric_roles.py
```

In the score tables, divide the IoU and F1 sums by the group size times one million. In the effect tables divide ppm by 10,000 to obtain percentage points. Higher and lower refer to the value of the metric, so higher cut failure is worse. For the interaction column the signs refer to a difference of paired differences and one image can contribute two units. [Daily log](../reports/daily/2026-12-20.md) records the implementation revisions and archive fingerprints. This development study does not change the held-out comparison.
