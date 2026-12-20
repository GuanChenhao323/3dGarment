# How much does a consistent panel contribute?

[Role protocol](panel-role-projection.md) · [Execution protocol](free-panel-execution.md) · [Amount screen](anonymous-role-amounts.md) · [Amount execution protocol](anonymous-execution.md)

## What can be changed on the same drawing?

Each image supplies a generated drawing from each of three Typed Sum fits (1212, 1214, 1215). All readers for that image and fit see the same Free coordinates and candidate stitches. The generator chooses panels and partners from named slots. Only the new readers dispense with names. The three fits share a Shape reader and the same 10,000 training programs. All 500 development images remain in each denominator. We reused 875 distinct within-image drafts. The 111 previously unseen oriented contours include 42 new unsigned panel multigraphs. Both are within the source collection.

We record an event for each image and fit, hence 1,500 events on 500 images. The paired differences give equal weight to each image after averaging over the three fits. Intervals use the 2.5th and 97.5th percentiles from 10,000 resamples of the 325 reference contour groups. They describe this development sample conditional on the fits. We used the same images for successive design decisions.

## What does the panel constraint change?

For each candidate stitch, Shape scores equality and both directions of easing and gathering. Edge subtracts log(2) for each endpoint whose role is unavailable on a compatible training boundary. Panel charges the same penalty but must choose one compatible profile to explain all endpoints of a given panel. An unsupported panel incurs no penalty. We maximize the sum of local scores less the penalties by eliminating discrete profile variables. All programs remain admissible. The [exact implementation](../scripts/panel_role_projection.py) handles self joins and parallel stitches. The [tests](../tests/test_panel_role_projection.py) compare it with enumeration.

The first comparison allows cyclic alignment of sewn edges preserving order and flip. The second uses the initial geometric assignment. A correct role includes the operation and directed side. A complete program also requires all numerical predictions within the 3 mm reference tolerance. Neither test uses the projected answer.

| Reader | Cyclic roles | Cyclic programs | Mapped roles | Mapped programs |
|---|---:|---:|---:|---:|
| Typed | 604 | 337 | 427 | 283 |
| Mode | 455 | 314 | 338 | 271 |
| Shape | 546 | 279 | 398 | 235 |
| Edge | 546 | 279 | 398 | 235 |
| Panel | 558 | 283 | 402 | 239 |
| Panel on 64 neighbours | 563 | 283 | 408 | 239 |
| Panel with shifted image | 262 | 191 | 197 | 158 |

Of 1,500 events, 904 admitted a cyclic alignment and 549 had a complete initial geometric match. Panel changed 468 stitches on 282 events, reducing endpoint disagreements with the best whole training profile from 1,091 to 366. Edge left 1,007. There were 29 unsupported panels. The additional mapped programs over Shape and Edge came from just **two images**, four gains and no losses, +0.27 percentage points [0.00, 0.75]. Against Typed, Panel gained two events and lost 46. Consistency with a training profile alone provides weak evidence for correctness on the current image.

[All readers and strata](../reports/freerole_counts.csv) · [Changes against Panel](../reports/freerole_effects.csv) · [Profile disagreements](../reports/freerole_choices.csv)

## Separating the numerical parameter from the operation

We exchanged numbers only where Typed and Panel agreed on the operation and donor. This changed 8,349 values. Panel rose from 239 to 270 mapped programs, with no losses. Typed fell from 283 to 253. The exchange left both counts unchanged on the 111 unseen contours. See [exchange totals](../reports/roleswap_totals.csv) and [paired transitions](../reports/roleswap_effects.csv).

We then kept Panel roles fixed and indexed 77,669 directed training observations. Starting from the donor and receiver, Structure reads each boundary once. It records free slots, flips, relative offsets on the two incident panels, and contacts with third panels. Context adds the predicted roles along these cycles. It backs off to Structure, then to the operation alone. On the 10,335 directed proposals, Context used 9,311 full keys, 695 structural keys and 329 operation-only keys. At each level we choose the observed value covering the most training acceptance intervals. Median uses the median of the same pool.

| Numerical estimate | Mapped programs | Correct directed seams | Correct directed seams on the 111 |
|---|---:|---:|---:|
| Shape | 239 | 1,927 | 411 |
| Operation only | 248 | 1,665 | 366 |
| Structure | 270 | 2,022 | 437 |
| Context | 273 | 2,013 | 449 |
| Median | 269 | 1,924 | 403 |

Context gained 34 mapped programs and lost none against Shape, +2.27 points [0.70, 4.06]. Compared with Structure, it gained three and lost none, +0.20 [0.00, 0.66]. It recovered nine fewer directed seams overall. The extra 12 correct directed seams on the 111 left the number of complete mapped programs unchanged at seven. Only 14 of 333 events on this subset had a complete initial geometric match, including zero of 126 on the nested 42. No estimate on these fixed addresses can supply a missing correspondence.

[Counts and backoff levels](../reports/portamount_counts.csv) · [Amount contrasts](../reports/portamount_effects.csv)

## What survived execution?

![Recovery, independent verification and joint success across readers](../paper/panel_role_projection.svg)

Each projection sees only its own requests. The budget is 10 mm of L1 motion per vertex. Verification checks the independent reference on the initial and final correspondence, the cutting checks and T2. Joint success requires verification, a complete recovered program and satisfaction of the generated requests. Reported repairs and new violations count seams on the initial assignment. A solver return can still leave violations.

Panel raised verified drawings from 219 to 220 and joint successes from 194 to 195 against **each** of Shape and Edge. This was one image under seed 1212. Both differences are +0.07 points [0.00, 0.21]. Cutting failures stayed at 216. Mean IoU and stitch F1 changed by −0.00010 and −0.00021 against Shape, and −0.00010 and +0.00001 against Edge. This meets the narrow within-family screen. Against original Typed, Panel gained one joint success and lost 30, a difference of −1.93 points [−3.54, −0.60]. It lost 23 against Mode without a gain.

After observing the first totals we [traced failures](../reports/panelpath_counts.csv) on individual predictions. Of four newly correct programs over Shape, one passed all checks. The other three failed to satisfy their own instructions. We minimized the maximum vertex displacement needed to satisfy the **emitted** 3 mm inequalities in the same linear motion model. Each of the three required 11.705 mm to the nearest micrometre. Among the 235 programs both readers recovered, Panel passed 194, failed its own requests on 35 and failed the cutting check on six. All 35 self-check failures needed over 10 mm. On the 111, the seven recovered Panel programs required between 11.689 and 15.529 mm. These calculations precede cutting and rematching and restrict stitched-edge directions. They cannot rule out more flexible motion.

[Role totals per fit](../reports/roleexec_counts.csv) · [Paired role effects](../reports/roleexec_effects.csv) · [Role changes](../reports/roleexec_changes.csv)

## Do the amount improvements warrant a change?

**Retain the original reader.** Compared with Panel, Context improved both endpoints. It introduced three cutting failures and removed two. Its mean pairing F1 fell by 0.00235, beyond the specified 0.002 margin. Both preservation tests therefore fail. Against Structure, Context changed no verified or joint decisions. Against Typed it lost five joint successes net and added three cutting failures net.

| Policy | Verified | Joint | Cutting failures | Seams fixed | New violations | Mean IoU | Mean F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Panel | 220 | 195 | 216 | 13,954 | 309 | .73905 | .76472 |
| Panel + Structure | 239 | 219 | 223 | 13,899 | 296 | .73945 | .76256 |
| Panel + Context | 239 | 219 | 217 | 13,903 | 298 | .73948 | .76237 |
| Typed | 232 | 224 | 214 | 13,917 | 280 | .73970 | .76269 |
| Mode | 248 | 218 | 219 | 13,742 | 315 | .73949 | .76444 |
| Equal lengths | 195 | 103 | 233 | 13,688 | 309 | .73755 | .76386 |

Against Panel, Context gained 19 verifications across seven images and 24 joint successes across nine images, with no losses on either measure. The respective paired differences are +1.27 points [0.20, 2.78] and +1.60 [0.22, 3.28]. Sixteen verification gains occurred among the 34 newly recovered programs, and three where neither program was correct. Independent geometric success alone does not certify that the intended rule was recovered.

Of the 34 newly recovered programs, 24 passed jointly and ten failed their own instructions. Eight required more than 10 mm in the linear model. The [other two events](../scripts/check_panel_motion.py) shared one drawing and one request on the same image. The unscaled solver step met all requests but introduced a new cutting defect. The guarded step left three violations per event. The minimum-radius solution retained an existing cutting defect. Two residuals per event also exceeded the exact 3 mm threshold by at most 0.00001 mm. The reported endpoint uses the original strict comparison.

All three additional programs relative to Structure required 18.941–20.628 mm in this model. Both methods verified and passed jointly on exactly the same events, though Context had six fewer cutting failures. Neither verified a complete pattern on the 111. Estimating a better number cannot compensate for a missing partner or a starting shape outside the allowed motion range. Future comparisons should change the proposed geometry or partner selection **before projection** and retain these same protections.

[Amount totals per fit](../reports/valexec_counts.csv) · [Paired amount effects](../reports/valexec_effects.csv) · [Changes](../reports/valexec_changes.csv) · [Post hoc stages and movement bounds](../reports/panelpath_counts.csv)

## Reading the archives

The role comparison added 1,781 distinct solves and the amount comparison added 1,237 after reuse on identical within-image drafts and commands. All arms retained 1,500 outputs with no rejection or solver exception. Full receipts for the two solutions, grades and summaries begin with aee0b63a, 1661f5fb, 4d482e0f and 8654a721, 673db4a5, 09ca4d83, respectively.

Effect tables subtract the baseline from Panel or Context. Binary differences are percentage points. IoU and F1 differences are parts per million. Seam count differences are means per image and fit. Totals sum quantities over each fit. The changes tables name the first failed check on the losing arm. In the post hoc stage table, gain and loss refer to complete program recovery. The first-failure columns count events on the arm with the correct program, using the intervention when both recovered it. For example, `self_pass` counts failures to satisfy emitted requests. The movement columns partition those failures. Zero min/max values indicate an empty finite range. The 0.00001 mm numerical allowance applies only to the movement diagnosis.

## Reproduction

Start with the [Typed setup](typed-links-results.md#replay), [completed drawings and reference grades](native-forest-results.md), [source neighbours](connected-donors-results.md), [Shape model](cycle-shape-results.md) and [training amount archive](../scripts/fit_contour_amounts.py). Keep the training archive under `out`. Its manifest and the current manifest must refer to the same training programs. Use one CPU thread. Set `star`, `paired`, `refs`, `d`, `py` and the `twice` function as in the Typed setup. The latter runs a 16-image pilot on ranks 1–8 and 113–120 followed by the 500-image batch.

```bash
out="$HOME/sim_outputs/stitch_8b_fb129a5/conditional_amounts"
twice scripts/predict_free_panel_roles.py "$star" "$paired" "${d[0]}"
twice scripts/grade_free_panel_roles.py "$star" "$paired" "$refs"
twice scripts/execute_free_panel_roles.py "$star" "$paired" "$refs"
twice scripts/execute_free_panel_roles.py "$star" "$paired" "$refs" --grade
twice scripts/report_free_panel_roles.py "$star"
twice scripts/exchange_free_role_amounts.py "$star" "$paired" "$refs"
twice scripts/anonymous_role_amounts.py "$star" "$paired" "$refs" "$out"
twice scripts/anonymous_role_amounts.py "$star" "$paired" "$refs" "$out" --scoring
twice scripts/execute_anonymous_amounts.py "$star" "$paired" "$refs"
twice scripts/execute_anonymous_amounts.py "$star" "$paired" "$refs" --grade
twice scripts/report_anonymous_execution.py "$star"
nice -n19 "$py" -B scripts/trace_panel_execution.py "$star"
nice -n19 "$py" -B scripts/check_panel_motion.py "$star"
"$py" -B scripts/plot_panel_role_projection.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_panel_role_projection.py tests/test_free_role_amounts.py tests/test_anonymous_role_amounts.py tests/test_panel_execution_report.py tests/test_trace_panel_execution.py
```

For existing archives, replace `twice` with `nice -n19 "$py" -B`. On each of the four execution lines add `--first --replay` to repeat the pilot, or `--replay` to recompute all cases. On each of the seven other study lines add `--published` to verify the full archive and any released tables. Repeat the trace with `--published` to check the paired transitions and displacement bounds. Only aggregate results are in the repository. Raw predictions, reference assignments and solution steps remain on the research server.

The [initial shape study](local-shape-prior-results.md) changes vertex coordinates before the first assignment while holding the generated partners and commands fixed.
