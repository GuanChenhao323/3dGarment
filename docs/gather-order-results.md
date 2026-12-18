# Ordering gather ratios on generated patterns

A regression can place two multipliers in the right order and still miss both by more than the checker allows. The [previous image exchange](assignment-intent.md) held the *reference* program and donor roles fixed. Our [registered diagnostic](gather-order.md) begins with the Program model's own drawings, pairings, instruction types and directions. Only the grader knows the independent reference requests. The 500 development designs have been used repeatedly.

## Which gather is stronger?

Fit a linear model for log multiplier separately at each directed address using the same 10,000 programs, frozen image features, unit ridge penalty, minimum support of ten and fallback as the [previous hit model](visual-gather-votes.md). The log model estimates a continuous value. The hit model instead chooses a value likely to land inside a receiver-dependent interval. For the geometry control we measure the generated donor curve and divide by the generated receiver length, with the same predicted direction and a lower limit of 1.1. The controls already know the predicted type and side.

The 303 designs containing a gather other than 1.1 had 2,463 such reference stitches. Original independent matching found 675, of which 454 were declared as gathers in the correct direction. Of those, 426 had support at the most specific training address. We paired different images only when both the generated and the reference address repeated across the two designs. Each address includes the directed panel and edge names, flip and edge counts. We required the reference acceptance intervals to be disjoint. We used each image once, choosing the first eligible partner by input rank. This **conditions on correct matching and role prediction**. It tests local addresses and leaves the rest of the garment free to differ.

| Readout | Correct order | Tied | Reversed | Within 3 mm / 68 | Mean error, mm |
|---|---:|---:|---:|---:|---:|
| Address mean in log space | 0 | 34 | 0 | 2 | 32.82 |
| Generated curve ratio | 18 | 4 | 12 | 4 | 40.62 |
| Raw emission | 15 | 10 | 9 | 5 | 36.81 |
| Training hit frequency | 13 | 11 | 10 | 5 | 36.23 |
| Image hit regression | 25 | 0 | 9 | 9 | 31.20 |
| Image log regression | 25 | 0 | 9 | 3 | 29.33 |
| Rotated log regression | 14 | 0 | 20 | 1 | 34.57 |

The 34 disjoint pairs covered 24 generated addresses. The log model had 25 wins and nine losses (one-sided exact sign test against chance, p = .00452). On the 17 comparisons where it disagreed with rotating the training images within addresses, it won 14 and lost three (p = .00636). Omitting the most favorable single generated address left a margin of 13 wins. The tests assume independent exchangeable signs and are exploratory. Correlation across garment families could reduce the effective sample size.

When we dropped the requirement for matching reference addresses, a new greedy pairing produced 46 pairs. Log regression had 28 wins (p = .092 against chance) and hit regression 32. This is not a nested sample. The [full table](../reports/gather_order_pairs.csv) records ties, pair counts and probabilities in millionths. Its above and below columns always compare to rotated **log** regression. The registered signal test applies to log regression only.

## Absolute accuracy and the complete program

On the 454 correctly directed matched nonmodal requests, log regression reduced mean error from 29.82 mm for the original emission to 26.70 mm. It met the 3 mm test 60 times compared with 45 for the emission, 68 for the hit regression and 31 for generated length ratios. Among 37 complete nonmodal drawings, the same four readouts met the threshold on 5, 19, 18 and 20 requests respectively, out of 123 correctly directed nonmodal requests. On those 37 the log model recovered zero full programs. The 42 novel graph cases had zero complete correspondences. See [coverage](../reports/gather_order_coverage.csv) and [accuracy](../reports/gather_order_scores.csv).

We allowed an evaluator to pick the best candidate at each stitch. The original four policies could supply every required instruction on three of 303 designs. Adding all four new estimates left the count at three. Giving perfect values at **every correctly directed predicted gather** while preserving existing errors on other types would bring the count to 21. This is a conditional count of correct instructions. We did not project these privileged combinations or assume that they can be cut or sewn. The [decision](../reports/gather_order_decision.csv) finds evidence for ordering but insufficient usable candidates to justify another calibration or solver sweep.

## Where the missing gathers went

![Order and precision across 34 disjoint pairs, and a reference-assisted ceiling](../paper/gather_order.svg)

We [reconstructed the original geometric assignment](gather-loss.md) for both 8B models, checking every matched stitch against its archived reference endpoints. Of 2,463 nonmodal target gathers, all ran between different panels. The following outcomes are mutually exclusive in the displayed order. A missing panel or edge means no partner under the frozen geometric map. A match here tests the unordered pair only.

| Outcome | Program | Geometry |
|---|---:|---:|
| Generation rejected | 136 | 154 |
| Missing panel correspondence | 329 | 264 |
| Missing edge correspondence | 247 | 263 |
| Neither mapped edge used | 65 | 62 |
| One mapped edge used | 203 | 220 |
| Both edges sewn elsewhere | 808 | 734 |
| Required pair recovered | 675 | 766 |

The [per-seam results](../reports/gather_loss_seams.csv) count 176 Program designs with at least one nonmodal gather whose two edges are sewn elsewhere. That does not imply 176 recoverable designs. Independent shape matching can change the identity of similar panels, and other missing edges can block the same design.

We relaxed the stitching constraints while holding the shape-based assignment fixed. Each step asks whether a reference-aware choice could match **all** stitches of a design. The last column permits a different choice of generator per image at each step, never a mixture of panels from the two. No step checks orientation, dimensions or cutting.

| Allowed changes, 303 designs | Program | Geometry | Either |
|---|---:|---:|---:|
| Original prediction | 37 | 47 | 52 |
| Change only partners | 53 | 59 | 67 |
| Move contacts and preserve stitch count | 67 | 68 | 81 |
| Also change stitch count | 105 | 109 | 126 |
| Only require corresponding panels | 191 | 201 | 215 |

For either drawing, 187 of 303 could in principle realize all **nonmodal gathers alone** using existing mapped edges, compared with 126 for the entire stitch set. If we also forget geometry and freely assign panels by available edge count, the latter upper bound increases to 183. For 218 inputs at least one generator supplied enough panels. Allowing one additional edge raises 183 to 188, and two to 200. This capacity relaxation ignores order and does not construct a drawing.

On the 220 inputs where neither generator recovered the incident graph, changing only partners can recover zero complete matches, moving contacts with fixed count could yield seven and also changing stitch count could yield 52. Among 42 novel panel graphs only one drawing can support every required pair on the original geometric assignment even after changing the stitch count. Dropping geometry raises this to ten. The [bounds](../reports/gather_loss_stages.csv) distinguish insufficient slots from the failure to put a usable edge in the right place. The [registered condition](../reports/gather_loss_decision.csv) for transferring an entire alternative contact plan did not fire because partner-only headroom was 15, above the threshold of ten.

## Are the fifteen additional matches really rewiring problems?

We [inspected every eligible drawing](gather-permutation.md) from the two generators. We changed only the evaluator. First force like-named panels to correspond, then rerun exactly the original geometric assignment of edges. A second control also forces the same edge index on each side. Neither control alters an outline, a stitch or a predicted instruction.

| Designs with all required positions occupied | Inputs | Original | Named panels, geometric edges | Named panels and indices |
|---|---:|---:|---:|---:|
| Already complete on at least one proposal | 52 | 52 | 51 | 24 |
| Extra cases from the partner ceiling | 15 | 0 | 13 | 3 |

Every complete correspondence shown here also agreed on all stitch flips. Among the fifteen, twelve Program and ten Geometry drawings were eligible. Ten from each model matched completely with named panels and geometric edges, covering thirteen distinct inputs. In all twenty recovered drawings the original geometric panel assignment differed from the like-named assignment only by disjoint two-panel exchanges. This is evidence of sensitivity to panel identity. It does not establish that the pieces are physically interchangeable or that the names are always right.

Only one of those twenty like-named maps tied the original optimum within 0.000001 mm in summed panel Chamfer. Eleven cost more by up to 1 mm and eight exceeded 1 mm. The largest gap was 32.049 mm. These are counts of drawings with two possible predictions per input. In the [assignment table](../reports/gather_loss_permutation.csv), the either rows take a per-column union of designs, so overlapping cost categories must not be summed. Named matching also missed one previously complete design. We retain the original metric, avoid using these ambiguous corrections as targets and distinguish the lack of usable edges on new panel graphs from correspondence ambiguity on familiar ones.

## Reproduction

Use the private frozen inputs from [the vote study](gather-generation-results.md#reproduction) and [the original replacement grades](contact-swap-results.md). The scripts read the processed feature cache and sealed training labels. They require no new renders, no access to reserved scores and no accelerator.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
py="$HOME/venvs/sewable/bin/python"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
a="$z/address_65cde9b2/canonical_fd036c34"
draw="$a/inputs/generated"
lookup="$a/grade/generated"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
features="$HOME/sim_outputs/visual_a15c70a/frozen_e127656/project_6eb8869/full/features"
data="$HOME/sim_outputs/stitch_program_0f9e492/paired"
twice() {
    nice -n19 "$py" -B "$@" --first
    nice -n19 "$py" -B "$@"
}
twice scripts/read_gather_order.py "$data" "$features" "$val" "$draw" "$star"
twice scripts/grade_gather_order.py "$val" "$refs" "$draw" "$lookup" "$star"
twice scripts/bound_gather_loss.py "$val" "$refs" "$lookup" "$star"
twice scripts/audit_gather_permutation.py "$val" "$refs" "$star"
```

On existing runs verify private records and the public aggregates with these commands.

```bash
nice -n19 "$py" -B scripts/grade_gather_order.py "$val" "$refs" "$draw" "$lookup" "$star" --published
nice -n19 "$py" -B scripts/bound_gather_loss.py "$val" "$refs" "$lookup" "$star" --published
nice -n19 "$py" -B scripts/audit_gather_permutation.py "$val" "$refs" "$star" --published
"$py" -B scripts/plot_gather_order.py
```

The [daily log](../reports/daily/2026-12-18.md) records run identifiers. Pair membership is deterministic from the ordered per-design records and the frozen matching function. The released tables contain aggregate counts only.
