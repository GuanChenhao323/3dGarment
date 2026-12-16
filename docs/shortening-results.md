# A compatible ratio can still miss the seam

[Decision rule and evaluation gate](shortening-decision.md) were fixed in 6cac75ac. All 500 development inputs, pre-closure chords, generated pairs, predicted gather directions, model weights and final movement limits are shared. We change only how the decoder selects a ratio. All three policies reject the same 15 generations and satisfy every emitted instruction on the other 485 designs. They use no reference during generation.

| Decision | Direct hits / 756 | Mean direct error (mm) | Violations / 8,983 | Conflicts over 10% | Fixed / broken vs Median | Failing designs / 181 |
|---|---:|---:|---:|---:|---:|---:|
| Median | 143 | 18.570 | 977 | 862 | — | 69 |
| Window | 145 | 21.813 | 990 | 851 | 71 / 84 | 71 |
| Shortening | 144 | 19.796 | 1,097 | 845 | 43 / 163 | 93 |

Direct errors use the original predicted donor length and correctly oriented nonmodal reference gathers only. Median replays the [previous image readout](signed-feed.md). Final error counts include every fixed match. Failing designs are those with at least one such error among the complete Prior assignments. These are paired comparisons on the same assignments. Fresh correspondence could change them.

Shortening changes 2,015 of 2,174 generated ratios. On the 756 direct decisions the empirical mean shortening bound decreases by 0.45 percentage points (95% paired design bootstrap interval −2.66 to +1.72). The number of final conflicts requiring more than 10% shortening decreases by 0.034 per design (−0.090 to +0.018). Total final violations increase by 0.240 per design (+0.164 to +0.318). Among 181 complete designs it breaks 25 and fixes one at the design level. On 111 unseen targets it raises direct hits from 31 to 38 of 178 while final violations rise from 238 to 242. Neither rule replaces Median. Shortening failed the advancement gate, so we did not select it for rematching.

## What changed at the boundary?

The [retrospective breakdown](../reports/shortening_changes.csv) isolates the 118 matched, correctly oriented reference gathers with ratio 1.10. Median missed one. Shortening missed all 118. The other 46 new errors are 45 nonmodal gathers and one ease instruction. All 43 fixes are nonmodal gathers.

![Illustrative 220 mm donor and two receiver intervals](../paper/shortening.svg)

For the 117 newly broken modal joins, the model's highest mass and its median are both at the 1.10 boundary. In all 117 the alternative action is strictly preferred by expected shortening. All 117 have zero shortening cost against the boundary atom at the original generated lengths, even though the implied receiver lengths disagree by more than 3 and at most 6 mm. All fail on the decoded initial drawing. After final projection 115 still admit a simultaneous solution without shortening in the independent length relaxation.

For fixed donor D the two tolerance bands may overlap anywhere up to D |u − v| = 6 mm. The decoder aims for the center of the predicted band. That center can fail the reference as soon as D |u − v| exceeds 3 mm. At a distribution boundary the policy can move inward and cover some of the tail without incurring any shortening cost at the most likely value. This explains a systematic error already present before closure. Keep the bound for diagnosing incompatible instructions. It misses the placement of the realized solution inside the feasible region.

[Aggregate scores](../reports/shortening_scores.csv) sum error in micrometres and fractional shortening in millionths over the direct subset. Divide by direct to obtain means. [Paired intervals](../reports/shortening_pairs.csv) use micrometres for error and millionths for all other differences, per design or per eligible join as indicated by the denominator. [Boundary audit](../reports/shortening_counts.csv) is retrospective. No candidate was retrained on these errors.

## Reproduction

Use the [simultaneous closure archives](simultaneous-results.md) and set Probe to the sealed output of probe_feed_images.py. Root is a private directory containing draw and audit. Finish each eight-row pilot and its full run before starting the next script.

```bash
for flag in --first ""; do
  python -B scripts/draw_shortening_decision.py "$Vec" "$Signed" "$Probe" "$Root" ${flag}
done
for flag in --first ""; do
  python -B scripts/grade_shortening_decision.py "$Vec" "$Base" "$Root" ${flag}
done
for flag in --first ""; do
  python -B scripts/trace_shortening_changes.py "$Base" "$Root" ${flag}
done
for flag in --first ""; do
  python -B scripts/check_modal_shortening.py "$Vec" "$Base" "$Probe" "$Root" ${flag}
done
```
