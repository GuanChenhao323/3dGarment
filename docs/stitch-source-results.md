# What do the blind stitch proposals actually repair?

[Link screen](stitch-source.md) · [Proposals](../scripts/propose_stitch_edits.py) · [Fixed-map evaluation](../scripts/score_stitch_edits.py) · [Full pipeline](supported-links.md)

## Comparison with prior work

[PatternGSL](https://arxiv.org/html/2606.24564v1) represents connectivity with panel and edge identifiers at both ends. Its [project repository](https://github.com/Lagrangeli/PatternGSL) links the project assets. We use the published representation as a conceptual comparison. [Wang et al.](https://arxiv.org/abs/2607.21213) infer a panel graph and detailed seam correspondence from given panels. Their starting point differs from predicted panels, where even the number of usable edges can be wrong. [SewFusion](https://arxiv.org/html/2609.23548v1) generates panel geometry conditioned on discrete topology and exposes that generator to predicted context during training. Our [earlier context test](generated-context.md) used a conservative alignment to transport supervision. Here the question is whether the seams can be identified *after* both graphs and rough contours have been generated.

## Selecting edits without target labels

We used both 8B generators on the same 500 images. The address table uses only the original 10,000 training designs. For each generated stitch, Named checks whether the unordered pair of named edge indices and the flip appeared in training. It ignores panel sizes. Interval checks whether a Procedure instruction could fit even the optimistic length interval within 3 mm. Veto deletes only if both tests fail. Sized requires matching edge counts for training support. Emitted uses the model's own requests instead of Procedure in the veto. These policies are tied to the naming and subdivision conventions of the training corpus. A correct but unfamiliar request can be removed.

Peer attempts to import the other adapter's link set. Every used named panel must exist with the same edge count. Intersection keeps only shared links under that same condition. Transfer was available on 250 Geometry and 263 Program hosts. The difference arises because an unused donor panel does not need to be present on the host. These comparisons require two generations. Their overhead is separate from any solver cost.

The checker holds initial geometry fixed, recomputes panel and edge assignments and compares unordered links to all reference stitches. A complete match here ignores flip and constraints. Rejections remain failures. A hit in the last column means a newly complete link set falls on a design where the [reference-assisted experiment](paired-stitch-reach-results.md) found a verified solution. Its instructions and vertices are unavailable to the predictor.

| Host | Rule | Changed | Complete | Gained | Lost | Hit |
|---|---|---:|---:|---:|---:|---:|
| Geometry | Original | 0 | 141 | 0 | 0 | 0 |
| Geometry | Veto | 136 | 142 | 1 | 0 | 0 |
| Geometry | Named | 167 | 143 | 2 | 0 | 1 |
| Geometry | Interval | 302 | 114 | 0 | 27 | 0 |
| Geometry | Sized | 175 | 142 | 1 | 0 | 0 |
| Geometry | Peer | 86 | 129 | 2 | 14 | 0 |
| Geometry | Intersection | 73 | 129 | 1 | 13 | 0 |
| Program | Original | 0 | 126 | 0 | 0 | 0 |
| Program | Veto | 140 | 126 | 0 | 0 | 0 |
| Program | Named | 164 | 131 | 5 | 0 | 2 |
| Program | Interval | 303 | 100 | 0 | 26 | 0 |
| Program | Sized | 183 | 126 | 0 | 0 | 0 |
| Program | Peer | 99 | 116 | 2 | 12 | 2 |
| Program | Intersection | 89 | 116 | 1 | 11 | 1 |
| Program | Emitted | 139 | 126 | 0 | 0 | 0 |

The primary veto gained no complete Program drawing. Even a reference-guided subset of its deletions could not recover one. Named removed 811 originally unmatched and 15 matched Program joins. Its five new complete matches exhaust the opportunities among all subsets of those proposed deletions. Two of these designs have a reference-assisted coordinate witness passing verification. On Geometry, Named removed 835 unmatched and 19 matched joins. No method reached a complete match on any of the 111 unseen target contours, even allowing a reference-assisted subset of the proposed edits. A better decision rule over these exact candidates cannot solve that coverage problem.

[All effects](../reports/stitch_source_scores.csv) use the original assignment. Removed right and removed wrong count the removed links that were right and wrong, respectively. Added right and added wrong use the same convention. Subset counts initially incomplete cases where the missing or surplus links could all be corrected by selecting some of the proposed changes. One restricts that count to a single required edit. This choice uses the target. The [screen](../reports/stitch_source_decision.csv) selected only Named on Program. We also apply it to Geometry to keep the downstream comparison symmetric.

## Reprojecting the surviving stitches

![New T2 passes and changes in complete and verified designs](../paper/supported_links.svg)

The [projection protocol](supported-links.md) kept the original coordinates, edge subdivisions and retained operations before solving. All 167 changed Geometry drawings and 164 changed Program drawings were projected again. The other cases kept their original scores. The evaluator did not see the selected instructions as evidence of correctness. Every reference stitch is required for complete verification. The original 10 mm displacement budget applies to each solution.

| Drawing and rule | T2 before → after | Verified before → after | Joint before → after | Final IoU | Final stitch F1 |
|---|---:|---:|---:|---:|---:|
| Geometry Equal | 102 → 108 | 65 → 66 | 34 → 35 | .6788 | .6335 |
| Geometry Length | 91 → 95 | 66 → 67 | 47 → 48 | .6807 | .6366 |
| Geometry Procedure | 109 → 114 | 76 → 77 | 63 → 64 | .6805 | .6344 |
| Program Equal | 96 → 104 | 59 → 61 | 32 → 34 | .6706 | .6239 |
| Program Length | 89 → 94 | 62 → 64 | 44 → 46 | .6724 | .6191 |
| Program Procedure | 104 → 111 | 73 → 75 | 58 → 60 | .6724 | .6227 |
| Program Emitted | 108 → 115 | 76 → 78 | 64 → 66 | .6716 | .6218 |

All methods retain 500 inputs. The [score table](../reports/named8_scores.csv) counts cutting, rematching, recovery of all reference instructions and satisfaction of all predicted instructions in the same way as the [original comparison](paired8-results.md). The last two conditions are required in addition to verification for joint success. These are separate single-policy solutions. The [selective gather rule](selective-gathers-results.md) is absent from this comparison.

**The two new Program Emitted verifications already passed T2 before filtering.** Both recovered and satisfied the full program after filtering. All seven newly passing T2 designs remained incompletely matched. Three had unseen target contours. No previously passing design failed T2 or verification under the filter. The [switch table](../reports/named8_switches.csv) distinguishes passing a new endpoint from passing two endpoints on the same design. Program Emitted matched 7,617 of 14,266 reference joins on the initial map after filtering, down from 7,632. Its mean rematched stitch F1 nevertheless rose by .011289 (95% interval .008230 to .014555). Removing incorrect pairs can improve precision while recall on the original map falls.

On the same filtered Program drawings, Emitted gained five and lost two verifications against Procedure. Comparing **both filtered generators**, Program Emitted gained 15 and lost 14 verifications against Geometry Procedure (+0.2 percentage points, −2.0 to +2.2). It gained 22 and lost 21 T2 passes (+0.2 points, −2.4 to +2.8). Mean panel IoU was lower by .008938 and stitch F1 by .012636. The [paired intervals](../reports/named8_effects.csv) use 10,000 resamples of 500 images with seed 1212. The difference from the stronger control remains inconclusive.

## Does the geometry need to change for T2 to pass?

We ran the [crossed check](filtered-t2.md) on every changed T2 verdict, pairing original and filtered link sets with both solutions. We recomputed the initial independent transfer for each link set, checked that every retained assignment was unchanged and required both original diagonal scores to reproduce. The first replay covered ranks 1–8 plus the first eight designs with at least one switch.

| Policy | T2 gains | Deletion alone sufficient, motion alone insufficient | Either alone sufficient | Both needed |
|---|---:|---:|---:|---:|
| Geometry Equal | 6 | 5 | 0 | 1 |
| Geometry Length | 4 | 2 | 0 | 2 |
| Geometry Procedure | 5 | 3 | 0 | 2 |
| Program Equal | 8 | 5 | 0 | 3 |
| Program Length | 5 | 2 | 1 | 2 |
| Program Procedure | 7 | 3 | 1 | 3 |
| Program Emitted | 7 | 4 | 0 | 3 |

No switch required movement alone. For Program Emitted, four gains were reproducible on the old coordinates by deleting links. In those four, all prior failures were equality checks on deleted, unmatched joins. All four drawings did move when solved again. The replay shows the movement was unnecessary for the T2 change. The other three required both changes. The [crossed results](../reports/named8_cross.csv) count switches within a policy. Designs can contribute to multiple rows. These counts exclude stable verdicts by design and must not be used to estimate a general effect of freezing geometry.

## Decision

Keep the filtering control as a test of how T2 responds to missing predictions. None of the methods obtained complete matching on the 111 unseen contours. The observed improvements on familiar structures are conditional on a name-based vocabulary. They do not justify requiring a training occurrence for every new construction. We stop tuning the deletion rule. The unresolved problem is how to generate contours with enough edges in the right locations and with lengths compatible with the intended stitch roles. Any test of this change must preserve design coverage and compare against an equally trained geometry and pairing model.

## Replay

Use the [same 8B archives](paired-stitch-reach-results.md#replay) and the [address study](instruction-capacity.md). Set `Draw` and `Lookup` to the generated input and grade directories under the canonical address study, and `Fit` to its training table. Retain the private outputs and release only aggregate tables. Use the following order to ensure that proposals are sealed before their scores.

```bash
twice() {
  "${cpu[@]}" "$@" --first && "${cpu[@]}" "$@"
}
twice scripts/propose_stitch_edits.py "$star" "$Study/paired" "$Validation" "$Draw" "$Fit"
grade=("$star" "$Study/paired" "$Validation" "$Draw" "$REF" "$C/paired" "$Continuation")
twice scripts/score_stitch_edits.py "${grade[@]}"
"${cpu[@]}" scripts/score_stitch_edits.py "${grade[@]}" --published
twice scripts/project_supported_links.py "$star" "$Study/paired" "$Validation" "$Draw" "$Fit"
checks=("$star" "$Study/paired" "$REF" "$Lookup")
twice scripts/grade_supported_links.py "${checks[@]}"
"${cpu[@]}" scripts/grade_supported_links.py "${checks[@]}" --published
cross=("$star" "$Study/paired" "$Validation" "$Draw" "$REF")
twice scripts/cross_filtered_t2.py "${cross[@]}"
"${cpu[@]}" scripts/cross_filtered_t2.py "${cross[@]}" --published
```

For existing archives the published checks suffice. Regenerate the figure with `"$PY" -B scripts/plot_supported_links.py`. The structural check repeats the geometric correspondence for every accepted output. The projection grade check repeats the first eight images, verifies all case receipts against both parent runs and regenerates all paired tables. To repeat the full geometric evaluation omit the published flag. The final check repeats all crossed T2 cases. See [receipts](../reports/daily/2026-12-19.md).
