# When to enforce a predicted gather

The [joint projection audit](protected-projection.md) located 91 of the 97 additional ordinary seam violations at predicted gathers. We test whether suppressing ambiguous predictions preserves the intended operation while protecting ordinary seams. This is exploratory work on the same development inputs.

## Design

We freeze the plain image generator, its original stitches and outlines, the declaration head, the conditional ratio distribution and the [10 mm solver](protected-projection.md). For a predicted gather, let p be the five-class softmax probability of its selected direction. Let a denote the conditional median ratio, b a potential true ratio and L the original predicted receiver length. Under an ideal projection with the receiver fixed, the estimated probability of satisfying the declared length tolerance is

$$m = \sum_b P(b \mid \text{directed gather}) \, \mathbf{1}\{L|a/b - 1| \le 3\text{ mm}\}.$$

We only reconsider proposals classified as gathers. Retained proposals keep their original direction and median ratio. Other stitches use equality, including ease. We compare four policies.

- **equal_count** applies equality throughout.
- **median_count** keeps all proposed gathers.
- **majority** keeps a gather if p exceeds one half.
- **coverage** keeps a gather if p times m exceeds 1 − p. This conservative approximation credits equality with all remaining probability, even when the remaining mass includes the opposite direction. The model probabilities are uncalibrated. Joint motion can change the receiver length.

The two new policies reuse the sealed equality or median result whenever the chosen operations coincide. Mixed decisions use the original outline and the same projection routine, with one additional protected solve. Identical mixed decisions share a solve. This yielded 261 new projections. Decisions use only the frozen predictions and model states. Independent scoring opens reference declarations after sealing, rechecks 10 mm displacement and cutting defects for each new solution and rematches the edited drawing. A generation failure remains in the denominator. A retained gather can lack an independent match, and a correctly located directed gather can still fail the amount check.

## Reproduction

Use the variables, single-thread settings and archives in [joint projection](protected-projection.md) and [the pair model](pair-readout.md). The first pass uses eight inputs and can be scored separately. Use new output directories under home.

```bash
set -e
d="$OUT/anonymous/full"
r="$d/readout"
u="$r/distribution"
j="$u/protected"
g="$j/gate"
cpu=$(python -B -c 'import os; print(min(os.sched_getaffinity(0)))')
for flag in --first ""; do
  nice -n19 taskset -c "$cpu" python -B scripts/solve_gather_gate.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$d/plain_pred" "$r/fit" "$r/pred" "$u/pred" "$j/solve" "$g/solve" $flag
  nice -n19 python -B scripts/score_gather_gate.py "$PAIR" "$REF" "$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$u/pred" "$j/solve" "$j/grade" "$g/solve" "$g/grade" $flag
done
```

## Results on the 500 development inputs

| Policy | Ordinary violations / 7,315 | Gather violations / 872 | Total violations | T2 | Verified | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equality | 695 | 834 | 1,529 | 82 | 43 | 0.6706 | 0.6607 |
| Median | 792 | 662 | 1,454 | 100 | 60 | 0.6731 | 0.6600 |
| Majority | 773 | 672 | 1,445 | 100 | 60 | 0.6730 | 0.6596 |
| Coverage | 709 | 702 | 1,411 | 101 | 60 | 0.6712 | 0.6611 |

The [full table](../reports/gather_gate_summary_500.csv) includes the four failed generations in all design denominators. The [seam counts](../reports/gather_gate_seams_500.csv) compare original matches. Relative to median, coverage fixed 128 ordinary violations and introduced 45. It fixed 12 gather violations and introduced 52. All 40 net additional gather failures occurred outside the modal 1.10 ratio. Relative to equality, coverage still saved 132 net gather violations and added 14 ordinary violations. Of those 132, 109 came from the modal ratio.

Of [2,420 gather proposals](../reports/gather_gate_roles_500.csv), 1,523 lacked an independent match. The remaining 897 included 690 correctly directed gathers, 20 reversed gathers and 187 ordinary seams. Majority removed 28 false gathers and 27 correct ones. Coverage removed 159 false gathers, 372 correct ones, 18 reversed and 1,175 unmatched. At matched addresses where it removed a gather it fixed 78 violations and introduced 46. Elsewhere it fixed 62 and introduced 51. The two sets overlap geometrically through shared vertices.

The [paired changes](../reports/gather_gate_contrasts_500.csv) for coverage relative to median were −0.086 violations per design (95% design bootstrap interval −0.172 to −0.004), −0.001850 IoU (−0.002906 to −0.000849) and +0.001114 F1 (−0.005251 to +0.007730). T2 gained two designs and lost one. The same 60 designs passed verification, including none of 111 with training-unseen topology. Coverage gave 404 violations there, compared with 436 for median and 408 for equality. These are development diagnostics after prior inspection of this cohort.

**Decision.** Coverage met the aggregate count criterion. Removing more than half of correctly directed gathers and losing contour fidelity makes it unsuitable as the default for preserving construction intent. Keep median as the comparison point. The next question is whether training a role predictor on generated stitch contexts can reduce false assignments without discarding so many true gathers. [SewFusion, Eq. 7](https://arxiv.org/html/2609.23548v1) conditions a geometry learner on predicted topology. An analogous test here requires explicit correspondence between generated and annotated seams during training. It must account for unmatched edges separately and avoid assigning a reference relation by sequence position alone.

The [training-context study](training-contexts.md) tests whether agreement on directed addresses provides sufficient supervision for this comparison.
