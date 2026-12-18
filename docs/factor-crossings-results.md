# Composing endpoints did not improve graph selection

[Blind protocol](factor-crossings.md) · [Conditional checks](crossing-support.md) · [Decomposing panel masks](panel-occupancy.md)

![Image selection and reference-conditioned choices](../paper/crossing_factors.svg)

## What the image model generated

We reuse the Vertical image model on the same 500 development inputs. It proposes panel masks and stitches, with slots learned from named training panels. This test ends at discrete structure. The exact column checks signed cyclic contours including unstitched edges. It does not measure coordinates or compliance with a requested gather.

The option count across all slots increased from 3,050 to 3,423. Of 45 crossing slots, 25 gained choices. Within each slot we condition on the directed multiplicities and the permutation pairing the ports. A product of the two endpoint distributions preserves each marginal. Restricted uses this score only on original choices. Open permits the entire product. All three methods produced four valid proposals on every image. Each proposal after the first must change some named panel presence or pair multiplicity. Anonymous graphs may still repeat.

| Image scores and vocabulary | Graph / 500 | Signed order / 500 | Exact / 500 | Novel graph / 42 | Novel graph in four / 42 |
|---|---:|---:|---:|---:|---:|
| Original | 328 | 316 | 189 | 6 | 13 |
| Restricted | 328 | 316 | 190 | 6 | 13 |
| Open | 328 | 316 | 190 | 6 | 13 |

The set of graph hits for Open and Original was identical for both the selected plan and the top-four search, which covered 373/500. Only a reference selector knows which alternative matches. On 111 unseen signed contours the three methods each recovered six exact first choices and ten with reference selection. Open gained one exact contour and lost none overall against Original. The paired 95% interval from 10,000 resamples of 325 signed-contour clusters is 0 to +0.66 percentage points. The gain is already present with Restricted. Open used a new option on three images at rank one and six within four. No proposal using such an option matched its target graph. Neither registered threshold was reached. We stopped before coordinate generation.

[All counts](../reports/factor_crossing_counts.csv) · [Paired effects](../reports/factor_crossing_pairs.csv) · [Decision](../reports/factor_crossing_decision.csv)

## Why inventory and proposal coverage differ

In the [earlier exchange study](interface-results.md), 13 of 42 novel graph targets first became attainable only when we allowed new crossings between two intact regional donors. All 13 already have complete named plans using original options when each local decision can come from a different donor. These constructions have different restrictions. The 13 are not a count of targets missing a training label.

Among 1,086 nonempty reference crossing bundles, the original vocabulary lacked three. Open supplied two of these, neither ranked in its local top four including absence. Over the 42 novel designs, Open covered all 184 crossing labels, of which one was new. With all families included, the number of directly expressible named plans rose from 40 to 41 out of 42 and from 495 to 497 out of 500. This is stricter than checking whether any renamed graph is possible. The [full vocabulary diagnostic](local-recombination-results.md) already covered all 42 anonymous multigraphs with reference assistance.

## Which reference decisions change the result?

We separately reveal one entire decision family, including absences, and solve for the remaining variables with the same Open scores. These interventions supply unequal amounts of information. All results include failures.

| Supplied information on 42 novel targets | Both counts | Graph | Signed order | Exact | Graph gains / losses vs blind |
|---|---:|---:|---:|---:|---:|
| None | 7 | 6 | 5 | 2 | 0 / 0 |
| Crossing bundles | 17 | 16 | 12 | 8 | 10 / 0 |
| Panel set | 18 | 13 | 9 | 4 | 7 / 0 |
| Panel masks | 41 | 40 | 27 | 27 | 34 / 0 |
| Internal bundles | 38 | 37 | 33 | 29 | 31 / 0 |

All ten gains from revealing crossings occurred among the 40 designs with a nonempty crossing. Revealing a complete mask or internal family failed on one design each because required options were missing. No solve hit its node limit. These results justify testing what information in an occupied boundary matters. They do not show how to infer it from an image.

[Named target coverage](../reports/crossing_support_inventory.csv) · [Interventions](../reports/crossing_support_reveal.csv)

## Which part of a mask matters?

We held the named panel set fixed and progressively varied what the optimizer knew about each present panel. Degree counts occupied edges, including two for a self-seam. A complete mask identifies their positions. The last two columns ask whether *all* present slots have the correct local class in the specified ranks, summing the scores as probability mass within each class before imposing any compatibility constraint. Missing classes fail. For the panel-set intervention there is just one class once presence is supplied.

| Reference information / 42 | Graph | Signed order | Exact | All first | All in four |
|---|---:|---:|---:|---:|---:|
| Panel set | 13 | 9 | 4 | 42 | 42 |
| Set and total edges per panel | 28 | 18 | 18 | 2 | 34 |
| Set and degree per panel | 41 | 28 | 11 | 4 | 35 |
| Set and both counts per panel | 40 | 27 | 24 | 2 | 25 |
| Complete masks | 40 | 27 | 27 | 1 | 24 |

With degrees supplied, the graph gained 28 hits and lost none relative to presence alone. Adding total edges to degrees recovered 13 additional exact contours with no exact losses, at the cost of one graph when the stricter joint requirements became infeasible. Total edge counts alone also led to one infeasible solve. Giving positions in addition to both counts added three exact matches. Thus degree is the first priority for recovering incidence, while subdivision still matters for exact contours. Conditioning on degrees also gives the total number of stitches. The previous [unordered histogram](profile-conditioning-results.md) reached 36 graphs with a different model, so the difference cannot isolate the value of slot identity.

The conditional result is far from a working predictor. Even with known presence, the independently highest scoring degree class was right everywhere on only four designs. The top four contained all required degrees on 35, without any guarantee of selecting or jointly realizing them. The previous [slot degree predictor](profile-head-results.md) recovered five novel multigraphs. Repeating independent degree supervision would not test a new hypothesis. The remaining question is whether geometry can constrain the *joint* choice of panel degrees and subdivisions before partner selection.

[Conditional counts](../reports/panel_occupancy_counts.csv) · [Paired changes](../reports/panel_occupancy_pairs.csv)

## Replay

Use the [private environment](typed-links-results.md#replay) and the [sealed interface archives](interface-results.md) through `swap_closure`. Keep the training data, logits, diagnostics and plan witnesses under the original server account. For a fresh study, run the first four commands after setting the environment. To verify an existing archive use only the final loop and figure command.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/factor_crossings.py "$star"
twice scripts/grade_crossing_factors.py "$star" "$paired" "$refs"
twice scripts/audit_crossing_support.py "$star" "$paired" "$refs"
twice scripts/probe_panel_occupancy.py "$star" "$paired" "$refs"
for check in grade_crossing_factors audit_crossing_support probe_panel_occupancy
do
    nice -n19 "$py" -B "scripts/$check.py" "$star" "$paired" "$refs" --published
done
"$py" -B scripts/plot_crossing_factors.py
```

The first command generates from training options and image scores alone. The published checks reconstruct the archived proposals and conditional witnesses and compare their aggregate tables byte for byte. The checks use the 16 pilot ranks and the fixed 500-image order recorded in the [daily log](../reports/daily/2026-12-18.md). Only the pilot and training-novel ranks require conditional solves. No design in the reserved experiment enters this analysis.
