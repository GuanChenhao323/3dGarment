# Which coordinate changes should be applied?

[S58 and S60](port-panel-results.md) showed a cost to geometric fidelity when a solver is allowed to change every drawing, even those it cannot bring into agreement with the instructions. These exploratory comparisons reuse the same 500 development images. The unsigned Plain drawing and generated stitching are identical for all rows. The late reader uses the image and finished panel layout. No reference labels enter either selector.

## S65. Requiring a complete repair

[Complete](port-acceptance.md) keeps the solved coordinates only if the entire predicted list is within tolerance. Subset additionally allows a strict subset of the original violations to remain, with no new ones. Otherwise both methods return the unchanged drawing, with the requested commands still attached. A return of the input is counted in all metrics. The 500 drawings had no generation or solver failures.

| Request and policy | Moved | T2 | Verified | Joint | With Late list | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original drawing | 0 | 11 | 10 | 5 | 9 | .75696 | .81226 |
| Equal, always | 494 | 100 | 62 | 36 | 50 | .75172 | .80427 |
| Equal, complete | 120 | 93 | 58 | 36 | 49 | .75704 | .81149 |
| Equal, subset | 476 | 100 | 62 | 36 | 50 | .75196 | .80421 |
| Late, always | 494 | 112 | 76 | 68 | 68 | .75348 | .79834 |
| Late, complete | 145 | 111 | 76 | 68 | 68 | .75683 | .80961 |
| Late, subset | 486 | 112 | 76 | 68 | 68 | .75358 | .79839 |

[Full scores](../reports/port_acceptance.csv) count independent geometrically assigned seams for T2. Verification requires complete and stable correspondence and cutting checks. Joint additionally requires the correct list and satisfaction of that list. The original and Equal rows use equalities in the joint column. The adjacent column attaches the same predicted Late list to every output without changing its coordinates.

**Most motion was dispensable for joint success.** Complete accepted 150 of the 500 Late solutions, five of which were already stationary. Returning the original drawing on the other 350 cost one T2 pass and zero verified or joint successes. Relative to always applying Late, mean F1 rose by .01127. Relative to raw, it still fell by .00264 [−.00585, .00025]. Neither Complete nor Subset met the [registered .002 margin](../reports/port_acceptance_gate.csv). These decisions use point estimates. The grouped uncertainty is descriptive.

**Motion matters even with the same commands attached.** When both solvers require a complete repair, Late gives 68 successes versus 49 for Equal with the Late list attached. Of the 19 gains, 15 repaired a failing original and four avoided damaging a passing one. No design regressed on this test. The difference was +3.80 percentage points [0.57, 8.83]. The independent verification difference alone was +3.60 points [−0.23, 8.93]. The second interval includes zero. [Paired changes](../reports/port_acceptance_pairs.csv)

On the 111 unfamiliar oriented contours, Late Complete verified one joint result. None of the 42 unfamiliar graphs had a complete self-satisfying solution. Rejecting a partial solution preserves the original failure on those inputs.

## S66. Does the score change at panel or edge assignment?

On designs whose F1 changed after Complete, we replayed the official score twice and inserted a third measurement. First freeze the raw panel assignment and match edges on the solved drawing. Then recompute the panel assignment and edge matches. The two increments sum exactly to the change in F1. This [diagnostic](port-drift.md) uses the reference. The order matters, and the analysis excludes cases with no net F1 change.

| Late Complete vs raw | Designs | Edge contribution | Panel contribution | Total |
|---|---:|---:|---:|---:|
| F1 increased | 5 | .000000 | .001559 | .001559 |
| F1 decreased | 8 | −.000080 | −.004122 | −.004202 |
| Net | 13 | −.000080 | −.002563 | −.002643 |

Contributions are sums of the per-design effects divided by **all 500**. All 13 changed panel assignment. Only one changed F1 when restricted to the original panel pairs. Thus panel reassignment accounted for about 97% of the net loss in this order. Stitch identities in the generated pattern were fixed throughout. [Assignment decomposition](../reports/port_drift_components.csv)

Before reference scoring, we tested one proxy. Return the raw drawing when two predicted panels move by a combined positive Chamfer distance at least as large as their initial separation. The rule vetoed 25 Late solutions, including three of the eight decreases and three of the five increases. Mean stitch F1 rose to .81014, still .00212 below raw. T2 fell to 98, verified geometry to 70 and joint success to 64. The [rule failed all three checks](../reports/port_drift_gate.csv). Future protection should address which panel is likely to exchange identity under an edit. Proximity alone was insufficient. [Scores](../reports/port_drift.csv) and [paired transitions](../reports/port_drift_pairs.csv) include the same control and unfamiliar subsets.

## Reproduction

Use the [private server setup](port-panel-results.md#replay) and the sealed S58 and S60 archives. Run from the research checkout with one CPU. For fresh outputs replace each replay with a pilot using `--first` and a full run without a flag. In both experiments the selector runs and seals before any target scoring. S65 joins grades of the fixed drawings. S66 recomputes correspondences for the diagnostic after sealing its panel guard.

```bash
for study in accept_port_projection port_drift
do
  "${cpu[@]}" "$s/$study.py" "$ft" "$star" "$paired" --published
  scorer=grade_port_acceptance
  if [ "$study" = port_drift ]; then scorer=grade_port_drift; fi
  "${cpu[@]}" "$s/$scorer.py" "$ft" "$star" "$paired" "$refs" --published
done
```
