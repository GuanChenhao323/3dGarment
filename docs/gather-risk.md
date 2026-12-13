# Can a generated constraint predict its own incompatibility?

The [protected-seam experiment](seam-trade.md) found that a solver can satisfy the model's instructions while making the required pattern unreachable. We separate the ability to recognize these conflicts from the ability to draw a better pattern. The study uses 500 development images, a single training seed and frozen projections. The 2,000 primary test inputs remain sealed.

## Blind score on a directed gather

The model supplies a donor, receiver and inverse gather ratio v. The [conditional readout](inverse-gather.md) supplies masses on 257 values of u. No reference enters the score. Assume temporarily that the direction and gather type are correct. Write [a,A] and [b,B] for the individual donor and receiver length bounds in the 10 mm movement family. For a true inverse ratio u, some donor D and receiver R must satisfy |uD − R| ≤ 3 mm. Intersecting with the receiver bounds gives the possible donor interval

    I(u) = [a,A] ∩ [(b−3)/u, (B+3)/u].

A joint solution also satisfies |vD − R| ≤ 3. This requires D in both I(u) and I(v), with D |u−v| ≤ 6. It suffices in the independent length box because three closed intervals on the receiver line have a common point whenever they intersect pairwise. Testing the lowest donor in the intersection is enough. The box ignores shared vertices and closure. We use the full closed-panel linear program for adjudication.

Our conditional score is the probability of failure of this joint test **among atoms with nonempty I(u)**. Zero feasible mass uses the uniform feasible distribution, then risk one if the grid has no feasible site. No evaluated seam needed that fallback. The marginal score instead counts any joint failure. The window score checks disagreement at the raw donor length. The uniform control uses equal weights in the same conditional test. Scores were sealed before independent adjudication.

## Risk ranking

Of 2,408 proposals in each arm, 1,041 had an original independent match and 828 had the correct type and donor. Among 711 correctly directed nonmodal gathers, 482 passed the independent head's own projected instruction. The reference alone was feasible on 385 of these across 117 designs. A conflict means that reference and prediction cannot hold simultaneously within the 10 mm motion budget, including closure and shape constraints. We keep the 97 intrinsically infeasible cases separate. The label uses the 3 mm tolerance and the archived numerical feasibility margin.

| Risk | Independent AUROC | Within AUROC |
|---|---:|---:|
| Conditional | .760 | .766 |
| Marginal | .753 | .757 |
| Window | .755 | .760 |
| Uniform | .742 | .742 |
| Raw donor length | .720 | .720 |
| Raw predicted residual | .536 | .511 |

For independent regression, 231 of 385 cases conflicted. Against donor length, the conditional score gained .040 AUROC (95% paired design bootstrap interval .005 to .076). Against uniform it gained .018 (−.020 to .056). Against the window it gained .005 (−.014 to .026). The latter intervals include zero. Within-program training gave 240 conflicts out of 404 eligible observations, with the same qualitative pattern. Both comparisons reuse the same images. Intervals use 10,000 resamples of whole designs and count ties by half. They are unadjusted. Including the frequent 1.10 ratio raises the independent AUROC to .860 because it adds 110 eligible cases without a single conflict.

At threshold .5 the independent conditional score detected 192 conflicts, missed 39 and raised 70 false alarms. Its Brier score was .188 against .201 for uniform. In the 21 reference-feasible complete nonmodal designs, releasing protection for flagged gathers increased the number with a reference-feasible solution from 3 to 15. The uniform score reached 17 but released 50 of 53 protected gathers, compared with 42 for conditional. These are privileged upper bounds. See [eligibility](../reports/gather_risk_flow_500.csv), [rankings](../reports/gather_risk_rank_500.csv), [threshold decisions](../reports/gather_risk_prob_500.csv) and [feasibility](../reports/gather_risk_gates_500.csv).

## Matched release budget

This post hoc control uses only solved predictions to choose the releases. For each design, count how many protected gathers the conditional threshold would release. Every comparator must release exactly that many, taking its highest scores with ties broken by generated stitch index. Only 130 independent-head designs had a budget strictly between zero and the number of protected gathers. Random selection uses the exact expected count within each garment, including the deterministic zero and full budgets.

The independent arm had 1,463 protected gather predictions, of which 1,031 were selected. This broader audit includes wrong types and directions. A selected prediction can be classified as a conflict only if its stitch has an independent match and that reference alone is reachable. Conditional risk selected 224 conflicts and 70 compatible predictions. Another 595 had no match and 142 had an unreachable reference. The unadjudicated cases remain in the selection count.

| Score | Detected conflicts / 301 | Of which nonmodal, correct direction / 231 | Reference feasible / 21 at 42 releases |
|---|---:|---:|---:|
| Conditional | 224 | 192 | 15 |
| Marginal | 224 | 192 | 15 |
| Window | 224 | 192 | 15 |
| Uniform | 219 | 188 | 15 |
| Length | 212 | 183 | 15 |
| Residual | 212 | 177 | 16 |
| Random expectation | 210.268 | 172.007 | — |

The difference in detected conflicts was +12 versus length (95% paired design interval +5 to +21), +5 versus uniform (−1 to +13) and +13.732 versus random expectation (+1.418 to +25.892). Resampling reflects variation across designs, with no Monte Carlo release noise added. We found no clear advantage over uniform geometry for ranking the nonmodal cases. This comparison fixes the conditional policy's budget per design, so it tests ranking within a garment. It cannot evaluate which garments should receive more releases. [Transitions](../reports/gather_budget_summary_500.csv), [paired counts](../reports/gather_budget_pairs_500.csv) and [gate checks](../reports/gather_budget_gates_500.csv) give the detailed results. Fields ending in milli are counts multiplied by 1,000.

## Projecting a distribution of instructions

A predicted inverse ratio is uncertain. A rule explicitly supplied by a designer can still be enforced as a point. We compare three new treatments of the same frozen distribution against the original median. All four use the same predicted type and donor, preserve the same initially satisfied point instructions, and use identical geometry, 10 mm movement bounds and cut checks. All line searches require improvement in the original median objective on residuals. A second pass never reads the reference.

For solved donor length D and receiver length B, let U be the discrete inverse ratio and m its lower median. We compare the following gather losses.

| Method | Loss |
|---|---|
| Median | ∣D m − B∣ |
| Half | 0.5 ∣D m − B∣ |
| Expected | E ∣D U − B∣ |
| Regret | E ∣D U − B∣ − D E ∣U − m∣ |

At a fixed D, choosing B = D m minimizes expected absolute residual, leaving an irreducible cost proportional to D. Optimizing D can thus reward shortening the donor even at the best receiver. Subtracting this affine term gives the excess expected loss relative to the best receiver for the current donor. It is nonnegative and convex for D ≥ 0. A point mass recovers the original point objective. At a fixed D, the expected and regret objectives differ by a constant.

To implement the exact piecewise linear epigraph, sort the 257 atoms. Let Fₖ and Mₖ be cumulative probability and cumulative first moment through atom k, both starting at zero. Let μ be the overall mean and c the subtracted expected absolute deviation, or zero for expected loss. A single nonnegative slack for the stitch is bounded below by every plane

    (μ − 2 Mₖ − c) D + (2 Fₖ − 1) B,    k = 0,…,257.

The active plane splits the atoms at B/D for D > 0. At D = 0 the maximum is B. We tested the envelope at knots, between them and at zero, and replayed the original median paths on the eight-design pilot.

## Generated results

All arms returned 498 drawings and retained two generation rejections. The median control matched its original aggregate results on the full development set and both training-support strata.

| Objective | Verified / 500 | T2 | Violations / 8,947 | Nonmodal hits / 711 | Predicted donors shortened / 2,408 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Median | 102 | 159 | 1,288 | 123 | 640 | .720150 | .708588 |
| Half | 102 | 159 | 1,249 | 116 | 675 | .719976 | .711040 |
| Expected | 102 | 160 | 1,269 | 102 | 1,112 | .719422 | .705942 |
| Regret | 102 | 160 | 1,262 | 111 | 639 | .720263 | .707268 |

Expected loss shortened 1,112 donors by more than 0.00001 mm. Its net change from the raw drawing summed to −442.540 mm across 2,408 predicted donors. Regret shortened 639 and gave +9,234.015 mm net change. Relative to expected loss, centering increased total donor length per design by 19.353 mm (95% paired bootstrap interval 16.421 to 22.466 mm), with 285 designs increasing and eight decreasing. This concerns motion, independently of agreement with the target.

Regret recovered 65 old violations and introduced 39 relative to median. It gained 19 hits but lost 31 on the 711 nonmodal gathers. It passed T2 on one additional design. No design changed verification, and none of the 57 fully matched nonmodal designs verified. Halving the point weight had fewer violations overall than either distributional alternative. We therefore retain the original point controls. [Scores](../reports/gather_regret_summary_500.csv), [seam transitions](../reports/gather_regret_local_500.csv) and [paired comparisons](../reports/gather_regret_pairs_500.csv) include all denominators. Local sums are micrometres, paired estimates are per-design means scaled by one million with lengths first converted to millimetres.

### Does a longer donor improve fidelity?

As a post hoc check, we tracked the same 711 correctly directed nonmodal gathers across 178 designs. Each generated endpoint pair was matched to the original reference addresses before projection. The grader checked donor identity and ratio against the independent program. Signed errors below are generated minus reference length. The raw row precedes any correction.

| Method | Donor bias (mm) | Receiver bias (mm) | Donor MAE (mm) | Receiver MAE (mm) |
|---|---:|---:|---:|---:|
| Raw | −35.357 | −1.320 | 51.261 | 19.284 |
| Median | −30.322 | −9.469 | 48.459 | 21.910 |
| Half | −30.727 | −9.226 | 48.606 | 21.858 |
| Expected | −35.103 | −10.350 | 50.051 | 21.879 |
| Regret | −31.033 | −8.781 | 48.621 | 21.492 |

Centering improved donor MAE by 1.430 mm relative to expected loss (95% paired design bootstrap interval 0.815 to 2.099) and receiver MAE by 0.388 mm (0.038 to 0.725). Relative to median, regret improved receiver MAE by 0.418 mm (0.190 to 0.655). The donor difference of +0.162 mm was inconclusive (−0.109 to +0.444).

Compared with the unprojected drawing, median decreased donor MAE by 2.802 mm but increased receiver MAE by 2.626 mm. No method eliminated systematic donor underestimation in this subset. The 117 modal gathers had a raw donor bias of +3.465 mm, so the sign does not generalize across all gathers. The analysis is conditional on generated matches and correct direction. A length bias can reflect correspondence or style errors as well as the coordinate model. [Length errors](../reports/gather_fidelity_summary_500.csv) and [paired MAE differences](../reports/gather_fidelity_pairs_500.csv) report both subsets. We next need to separate initial donor error from assignment error before changing the generator.

## Relation to other constraint work

[Casey et al., ICCV 2025](https://autodeskailab.github.io/aligning-constraint-generation/) use solver feedback in CAD constraint generation to address degrees of freedom, distortion and solve failures. Our diagnostic adds an external check of a proposed scalar instruction. Two constraints can each have a solution and still be incompatible with one another on the same stitch. [Bartol et al., EASE](https://arxiv.org/abs/2606.29419) specify local material allowance with body-surface scale fields. Here a directed gather ratio links two identified edge lengths. These address different aspects of design intent. We use these papers for positioning only.

## Reproduction

Use the environment and paths from [inverse-ratio prediction](inverse-gather.md), [paired supervision](gather-contrast.md) and the [preservation bound](seam-trade.md). The blind scripts use sealed inputs under the account's home directory. These commands require access to the private archives.

```bash
set -e
U="$C/risk"
L="$I/full"
D="$C/full"
for flag in --first ""; do
  "${py[@]}" scripts/predict_gather_risk.py "$B" "$D/pred" "$L/pred" "$U/blind" $flag
  "${py[@]}" scripts/grade_gather_risk.py "$B" "$G" "$D/pred" "$D/grade" "$H/bound" "$U/blind" "$U/grade" $flag
  "${py[@]}" scripts/match_gather_budget.py "$B" "$G" "$D/pred" "$U/blind" "$U/grade" "$U/budget" $flag
  "${py[@]}" scripts/predict_gather_regret.py "$B" "$L/pred" "$U/regret" --workers 2 $flag
  "${py[@]}" scripts/grade_gather_regret.py "$PAIR" "$REF" "$B" "$G" "$L/pred" "$L/grade" "$U/regret" "$U/projected" --workers 3 $flag
  "${py[@]}" scripts/compare_donor_fidelity.py "$PAIR" "$REF" "$B" "$G" "$L/pred" "$U/regret" "$U/projected" "$U/fidelity" $flag
done
```

## Where the missing donor length enters

The [directed length audit](../reports/donor_geometry_500.csv) revisits **unsolved** geometry. At evaluation time only, replay the independent image model with reference panel and stitch actions. The network still predicts coordinates, curve parameters, roles and amounts. Verify the role and amount predictions against the [receiver probe](receiver.md), and verify every previously matched donor and receiver error per design against the fidelity archive. On a stable seam we require identical ordered panel sizes, all directed stitch addresses and flips, and identity of both independently matched edge addresses. Replaying the same actions must reproduce the entire drawing.

| Nonmodal reference gathers | Designs | Seams | Mean donor error (mm) | Mean chord error (mm) | Donor MAE (mm) |
|---|---:|---:|---:|---:|---:|
| Given actions, all | 303 | 2,463 | −43.554 | −38.201 | 61.831 |
| Given actions, correct roles | 282 | 1,949 | −43.035 | −36.621 | 64.072 |
| Given actions, matched subset | 178 | 711 | −34.455 | −34.655 | 48.744 |
| Generated actions, same subset | 178 | 711 | −35.357 | −37.304 | 51.261 |
| Either replay, stable subset | 37 | 150 | −24.855 | −24.838 | 36.991 |

The [paired comparison](../reports/donor_geometry_paired_500.csv) on the matched subset gives a free minus given difference of −0.902 mm in signed error (95% interval −4.311 to 1.918) and +2.517 mm in absolute error (0.548 to 4.766). Intervals resample contributing designs 10,000 times with seed 1212 and retain seam weighting. The stable subset still loses 24.855 mm on average (interval −37.672 to −12.080), nearly all in endpoint separation. For the common 1.10 ratio, the stable subset of 65 seams instead has mean error +4.979 mm (−4.794 to 14.761). A uniform length increase could harm this group. These conditional comparisons motivate a training intervention on vertex placement. They cannot establish why the network underestimates lengths or estimate end-to-end success from selected matches.

After the commands above, run the following on the server. CSV lengths and interval endpoints are in micrometres. Short and long counts use a 3 mm threshold.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/trace_donor_geometry.py "${args[@]}" "$PAIR" "$Rcv/full/fit" "$Rcv/probe" "$B" "$G" "$U/fidelity" "$U/geometry" $flag
done
```

The [endpoint training and closure study](gather-span.md) tests this intervention, including the cost imposed on adjacent seams.
