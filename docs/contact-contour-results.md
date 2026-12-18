# Reconstructing the contour of a replacement panel

We fixed the 500 [unconditional Free choices](contact-swap-results.md) including 296 edits and 32 original rejections. The host is a Program prediction. The incoming outlines and connections come from a second generator conditioned on the same image. In this study we only change how the incoming panels are drawn. The [protocol](contact-contours.md) fixes the budget and the decision before new construction. All comparisons are exploratory on a repeatedly studied development set.

## A boundary length induces a chord in the new contour

For each incoming edge at the interface we measure its opposite **generated** curve. We propose an incoming length by equality, the address lookup trained on measured curves (Length), or the same lookup trained on drafting declarations (Program). With a gather the donor has to be longer by the declared factor. Ease gives an interval. We choose its nearest point.

Scale each crossing edge vector by requested length divided by original length. Fit all the panel vertices together by least squares against these vectors with weight 1, against their original differences elsewhere with weight 0.2 and against their original positions with weight 0.02. This preserves connectivity. Shrink the step uniformly per panel to at most 25 mm L1 motion at any vertex. Halve if a chord would reverse. Transport each curve by the similarity between its original and new chords. This also moves control points, which have no separate cap. Freeze the resulting controls for the original 10 mm endpoint solver. The extra 25 mm applies after the discrete edit and before projection. It does not bound the difference between a removed panel and its replacement.

We keep the mixed program fixed in the primary comparison. It uses the host's emitted instructions on retained stitches and the Procedure lookup on all incoming stitches. The initial two rows below use the original 10 mm solver without the extra construction. Each construction changed 233 designs. Program reached its cap on 165. All 605 distinct new drawings parsed. Each row includes 32 original rejections and eleven designs without a match. There were no solver or instruction rejections.

| Drawing with mixed projection | Complete | T2 | Verified | Joint | Cuts failed | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Program host | 126 | 108 | 76 | 64 | 38 | .6712 | .6105 |
| Free replacement | 141 | 92 | 66 | 59 | 52 | .6687 | .6292 |
| Equal | 142 | 98 | 68 | 60 | 52 | .6680 | .6298 |
| Length | 142 | 98 | 68 | 60 | 55 | .6682 | .6290 |
| Program | 141 | 98 | 68 | 60 | 55 | .6682 | .6280 |

The three matched constructions agreed on **every** verification and Joint decision. Program recovered two of the 13 lost verifications. Among 44 newly compatible graphs, the same total of three verified. Across all inputs the verification difference versus Free was +0.4 percentage points with a 95% paired interval [0, +1.05] from 10,000 resamples of 325 signed contour groups. Relative to the original host it gained three and lost eleven, a difference of −1.6 points [−3.67, +0.22]. The [decision](../reports/contour_edit_decision.csv) rejects this change. The 303 nonmodal designs still yielded just one verification. No design verified in the 42 novel graph cases or among the 220 inputs where both 8B proposals missed the required connectivity.

Changing **both** construction and final instructions produced 53, 53 and 65 verifications for all-Equal, all-Length and all-Procedure. Procedure gained twelve over Length with no losses [+0.62, +4.78] percentage points for the paired interval, but increased cutting failures from 43 to 45. This includes designs without any change to geometry during construction. It does not isolate the benefit of using declarations to draw the new contours. See [all outcomes](../reports/contour_edit_scores.csv), [paired transitions](../reports/contour_edit_pairs.csv) and [motion](../reports/contour_edit_motion.csv).

## Where the error moved

We independently transferred the reference rules **once** to the original Free drawing and followed those same stitch addresses on all constructions. This secondary diagnostic prevents a change of matching from concealing a new error. Among the 296 edits, 982 of 1,551 interface stitches, 284 of 335 internal stitches and 4,337 of 7,327 retained stitches had a reference match. Other stitches stay in the main assessment. Counts below show errors over 3 mm after mixed projection.

| Construction | Interface / 982 | Internal / 284 | Retained / 4,337 |
|---|---:|---:|---:|
| No redraw | 564 | 116 | 627 |
| Equal | 483 | 158 | 635 |
| Length | 487 | 146 | 626 |
| Program | 480 | 143 | 625 |

Program reduced interface errors by 84 and added 27 internal errors in aggregate. Of the 284 internal stitches, 48 passed on the raw Free drawing and failed after construction and projection. Unconditioned projection introduced none on these same stitches. The [full audit](../reports/contour_edit_seams.csv) also records residuals against the model's own requests, where interface errors fell from 881 to 627. The large difference between gains against predicted and transferred requests cautions against measuring success by self-consistency.

## Would a larger editable neighborhood help?

We used a [separate necessary condition](contact-contour-reach.md) on the 42 edited drawings with complete correspondence before redrawing. Each edge can move independently of adjacent edges. For a movable line or Bézier, compute a chord interval under independent 25 mm endpoint budgets and multiply by the original arc-to-chord ratio. Final fixed-control projection expands this interval by at most 20 mm on either side. This follows from the triangle inequality since the absolute derivative of each endpoint Bernstein weight integrates to one under the evaluator's positive quadrature. Release circular arcs and near-zero chords entirely during this relaxation. On untouched panels and after actual construction use the [local endpoint bound](free-seam-bounds.md). A drawing can remain infeasible even when every independent edge passes.

| Fixed original matches | Designs | Local only | Incoming free | Plus neighbors | All panels | After actual construction |
|---|---:|---:|---:|---:|---:|---:|
| Complete edits | 42 | 32 | 16 | 12 | 5 | 33 |
| Previous verification losses | 12 | 9 | 3 | 3 | 3 | 10 |
| Newly compatible graphs | 15 | 12 | 9 | 6 | 1 | 12 |

Cells count designs with at least one impossible reference request. The [observed exclusions](../reports/contour_edit_reach.csv) on the previous losses exceed the optimistic incoming-only count by seven. Allowing the neighboring panels to move cannot remove the three remaining exclusions in that subset. This motivated testing internal stitches.

## What if the drawing also respects internal stitches?

For two incoming edges with measured lengths a and b, project them onto the nearest permitted length pair before fitting the contour. On a required line A = r B the least-squares solution is B = (r a + b) / (1 + r²) and A = r B. Take the nearest boundary for violated ease and preserve an allowed pair. Use weight 1 for both edge vectors, including self-stitches.

The [diagnostic](contact-internal.md) keeps the 42 complete original assignments and counts drawings that meet every transferred length requirement within 3 mm. This omits cutting checks and re-matching. We also supplied reference instructions for diagnosis only. All 292 distinct constructions and both projections were kept privately.

| Conditions | Mixed construction and projection | Reference construction and mixed projection | Mixed construction and reference projection | Reference at both stages |
|---|---:|---:|---:|---:|
| None | 5 | 5 | 8 | 8 |
| Interface | 7 | 7 | 8 | 11 |
| Internal | 9 | 9 | 17 | 17 |
| Both | 10 | 10 | 11 | 20 |

With both conditions, changing only the construction to use reference requests reduced excluded seams from 85 to 56 but gave no extra all-seam successes under mixed projection. With reference projection it added nine. Equality and Length construction also reached ten under mixed projection. Five of the twelve previous losses met all fixed reference lengths, versus zero without redrawing. These [diagnostic results](../reports/contour_edit_internal.csv) triggered a [full-cohort test](contact-combined.md) with predicted requests.

## Both conditions on the full cohort

![Seam errors and whole-design results](../paper/contact_contours.svg)

The [follow-up protocol](contact-combined.md) added the internal conditions to every method with the same cap. We solved and rematched 395 new drawings after within-design deduplication. We kept the 32 original rejections and eleven cases without a match. All 500 designs contributed, including the 42 that motivated the follow-up. This reuse limits the interpretation to development evidence.

| Both conditions | Complete | T2 | Verified | Joint | Cuts failed | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal, mixed projection | 142 | 103 | 71 | 63 | 49 | .6680 | .6318 |
| Length, mixed projection | 141 | 102 | 71 | 63 | 53 | .6682 | .6286 |
| Program, mixed projection | 141 | 103 | 71 | 63 | 53 | .6682 | .6275 |
| Equal throughout | 142 | 90 | 58 | 34 | 70 | .6667 | .6297 |
| Length throughout | 141 | 78 | 54 | 45 | 39 | .6687 | .6261 |
| Procedure throughout | 141 | 100 | 68 | 59 | 43 | .6686 | .6265 |

With Program construction, the fixed-map interface error count went from 480 to 482, internal errors from 143 to 74 and retained errors from 625 to 620. The all-design verification count rose from 68 to 71. All three extra verifications came from one signed contour group, with a paired interval of [0, +1.94] percentage points. Against Free the five gains without losses were confined to three groups [0, +2.52] and recovered five previous losses. Compared to the host the method gained three verifications and lost eight [−2.68, +0.59]. Among 44 newly compatible graphs only three verified. There was one verification on the 303 nonmodal designs and zero on the 42 novel panel graphs. See [outcomes](../reports/combined_edit_scores.csv), [paired changes](../reports/combined_edit_pairs.csv), [seams](../reports/combined_edit_seams.csv) and [motion](../reports/combined_edit_motion.csv).

### Which stage benefited from program labels?

All three constructions with mixed projection agreed on every verification and Joint decision. A separate [factorial comparison](../reports/combined_edit_factorial.csv) holds each drawing constant while swapping the entire set of final instructions. The file uses `new` for the combined objective, `emitted` for mixed requests and `procedure` for applying the declaration lookup to every stitch.

| Fixed combined construction | Final lookup | Verified, 296 edited | Verified, 204 unchanged | Verified, all | Joint, all | Cuts failed |
|---|---|---:|---:|---:|---:|---:|
| Length | Length | 4 | 50 | 54 | 45 | 39 |
| Length | Procedure | 10 | 58 | 68 | 59 | 42 |
| Program | Length | 8 | 50 | 58 | 45 | 39 |
| Program | Procedure | 10 | 58 | 68 | 59 | 43 |

Under fixed Program construction, Procedure earned ten additional verifications with no losses [+0.23, +4.36] points compared to Length, with eight gains on unchanged designs. Joint increased by fourteen and cutting failures increased by four. On fixed Length construction the verification difference was fourteen [+0.87, +5.32] points. Swapping the construction affected the result under Length projection. The choice of construction and projection interact. The observed difference between the two end-to-end lookup pipelines cannot be credited solely to drawing the interface.

The combined objective [fails the registered test](../reports/combined_edit_decision.csv). The verification gains over crossing-only construction disappear when a single contour group is removed. We keep the original host for comparison. Further work should prioritize how the generator chooses the contacts and drafting instructions for unusual gathers. This experiment offers little justification for further tuning of contour weights.

### Related work and scope

[Cao et al.](https://cao-cong0.github.io/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/) model boundaries and seam endpoints with implicit fields. Their [released pipeline](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields#stitch-inference-and-draping) includes extracting patterns and predicting stitches from generated latents. Predicting a partner and constructing the two curved lengths are separable tests. [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) report that aligning panel heights can leave discrepancies along curved seams. [FittedGenes](https://arxiv.org/html/2611.28022v1#S3.SS2) considers panel splitting and bounded parametric edits for nesting. A split that deliberately preserves a known outline would test transport of constraints across an edit. It would not establish generation of a previously unseen topology from an image.

## Reproduction

Start with the private archives in the [replacement experiment](contact-swap-results.md). Use the unchanged source revisions and a Linux CPU environment with the same dependencies. All image, geometry, proof and instruction records are private. Every stage uses the same case ranks as the sealed input archive. The commands below use two low-priority workers for multi-process stages and one thread per numerical library.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
py="$HOME/venvs/sewable/bin/python"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
fit="$z/address_65cde9b2/fit"
lookup="$z/address_65cde9b2/canonical_fd036c34/grade/generated"
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
twice() {
    nice -n19 "$py" -B "$@" --first
    nice -n19 "$py" -B "$@"
}
twice scripts/form_contact_contours.py "$z/paired" "$fit" "$star"
twice scripts/grade_contact_contours.py "$paired" "$val" "$refs" "$star"
twice scripts/bound_contact_contours.py "$star" "$paired" "$refs"
twice scripts/probe_internal_contacts.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_contact_contours.py "$star" "$lookup"
twice scripts/form_combined_contacts.py "$z/paired" "$fit" "$star"
twice scripts/grade_combined_contacts.py "$paired" "$refs" "$star"
nice -n19 "$py" -B scripts/summarize_combined_contacts.py "$star" "$lookup"
```

For sealed runs invoke just the two summary commands with `--published` to check all thirteen tables against the release. The public figure can be reproduced separately with `python -B scripts/plot_contact_contours.py`.
