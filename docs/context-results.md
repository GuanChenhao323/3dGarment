# Does the rest of the garment help choose a seam instruction?

**Keep Typed as the archived baseline and Position as the strongest simple comparison here.** Joint image and plan conditioning recovered four more complete programs than image conditioning alone. Using a different image with the same plan recovered just as many as Joint. Neither of the two simpler policies that advanced to geometric execution cleared the [decision criteria](context-execution.md).

## What the predictor sees

The 500 development images go through the same [Joint Free generator](typed-transfer-results.md) for their coordinates and stitch pairs. The experiment varies only how instructions are attached to these outputs. Prediction uses 10,000 training examples, the fixed image projection and the predicted plan. Grading uses frozen independent geometric assignments. These cover 10,138 of 14,266 reference seams and all seams on 181 designs. Incomplete coverage precludes whole-program credit. We keep all 500 in the denominator. These designs have been used in earlier studies. The reserved 2,000 are separate.

For each local sewing option, we retained every distinct training vector and the bank medians. In the [registered screen](context-kernel.md), the target for vector c on training example i is one if **every** instruction in the bundle has the right operation and side and passes the 3 mm receiver test. Kernel ridge gives weights w for a query. We maximize the sum of w times these targets over the observations. Weights can be negative. Plan uses the other predicted sewing options, Image uses the frozen image features and Joint includes both and their interaction. Shift uses Joint with the next image. Frequency uses equal weights on all training occurrences of the option.

| [Blind choice](../reports/context_scores.csv) | Correct matched requests | Correct nondefault gathers | Complete programs |
|---|---:|---:|---:|
| Typed | 8,594 | 107 | 94 |
| Frequency | 8,635 | 101 | 95 |
| Plan | 8,635 | 83 | 96 |
| Image | 8,677 | 93 | 91 |
| Joint | 8,702 | 94 | 95 |
| Shift | 8,577 | 69 | 95 |

Joint [gained four programs and lost none](../reports/context_pairs.csv) against Image, +0.8 percentage points (paired 95% interval +0.2 to +1.6). Against Shift, Joint gained four and lost four. On a [separate signed correspondence](../reports/context_signed.csv) for the 177 exact structures, Joint recovered 70 programs, equaling Typed. None of the six recovered a complete program on the 21 initial family failures. Retaining the full bank removes the earlier [neighbor cutoff](neighbor-support-results.md) as an explanation for those residual failures.

## Why a higher total can conceal gather errors

Relative to Typed, Joint [gained 108 requests](../reports/context_families.csv) in total. Equality accounted for +90 and ease for +31. Gathers at ratio 1.1 were unchanged and other gathers lost 13. Only 11 of the net gains were on [fully matched designs](../reports/context_allocation.csv). Among nondefault gathers, 275 previous errors in amount alone [became family errors](../reports/context_transitions.csv).

A family with many plausible amounts can have a low score at every individual vector. Equality has no amount to estimate. To test whether this affects decisions, [Priority](context-priority.md) uses exactly the same weights and candidates. It first maximizes the weighted indicator for the entire vector of operations and donor sides, then maximizes the original score among candidates with that signature. Prior does this with equal weights and Rotated shifts the image. Locked fixes the Typed signature. Position is the [earlier per-position frequency rule](amount-selection-results.md) with fixed Typed labels.

![Nested counts for matched nondefault gathers](../paper/context_priority.svg)

On [1,149 matched nondefault gathers](../reports/priority_scores.csv), Priority increased correct families from 571 to 858, correct families and directions from 522 to 808, and correct requests from 94 to 124. The net family increase of 287 is close to the original loss of 295. Of the specific 275 regressions, Priority restored the family and donor on 206 and the amount as well on just 13.

There were 31 newly correct requests and one loss on these gathers. Across 500 designs, 15 improved and one worsened, a [mean change](../reports/priority_pairs.csv) of +0.060 correct requests per design (95% interval +0.026 to +0.100). Across all families, correct requests **fell** from 8,702 to 8,642. Whole programs went from 95 to 96, three gains and two losses (−0.6 to +1.0 percentage points). Prior, Rotated and Locked recovered 90, 92 and 93 programs. Position recovered 97 with 136 correct nondefault gathers. The [second screen](../reports/priority_gate.csv) stopped both Priority and Locked before projection.

## Which predictions worked as drawings?

Frequency qualified by matching Joint and beating Typed. Plan independently ranked first. We tested both under the same 10 mm L1 vertex displacement bound, reusing identical solves on the same design and computing 666 new solutions. All 500 reached the solver in each arm. Both controls reproduced [their earlier totals](../reports/number_scores.csv). Verification includes strict geometric checks, directed reference lengths, cutting and stable correspondence. Joint success additionally requires exact program recovery within tolerance before solving and compliance with the method's own requests afterward.

| [Policy](../reports/context_execution_scores.csv) | T2 | Strict | Verified | Joint success | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Typed | 112 | 85 | 80 | 76 | 72 | .742927 | .767457 |
| Position | 112 | 85 | 82 | 78 | 72 | .742399 | .767815 |
| Frequency | 118 | 89 | 87 | 77 | 75 | .740430 | .767239 |
| Plan | 113 | 84 | 80 | 76 | 75 | .741149 | .768802 |

Frequency verified five additional designs with no losses against Position. Joint success gained three and lost four. Plan gained one joint success and lost three. The [paired differences](../reports/context_execution_pairs.csv) use 10,000 resamples by design and by the 325 signed contour groups (seed 1212). Intervals are in percentage points.

| Joint success versus Position | Difference | 95% by design | 95% by group |
|---|---:|---:|---:|
| Frequency | −0.2 | −1.2 to +0.8 | −0.89 to +0.43 |
| Plan | −0.4 | −1.2 to +0.4 | −1.20 to +0.40 |

The [case transitions](../reports/context_intersections.csv) separate two failure mechanisms. Of the five new verifications under Frequency, three recovered every instruction and two still missed at least one. All four lost joint successes remained verified and satisfied their own predictions. All four lost independent instruction recovery. Across all 87 verifications, ten missed the program even though they followed their predictions. Under Plan, all three lost joint successes lost verification, and one of these also lost the program. Each transition uses Position as its starting condition.

Neither policy [passed](../reports/context_execution_gate.csv). Both increased cutting failures. Frequency also lost .002497 IoU against Typed. Only six of 111 training-unseen signed contours had full initial coverage, and none of 42 novel panel graphs did. No policy verified a design in either subset. The two structural diagnostics should be read separately. They do not establish coverage beyond a component library. A different numerical selector alone cannot recover absent stitch pairs.

## Replay

Use the [private environment and twice helper](typed-links-results.md#replay), including the original training and development inputs, the archived [number controls](amount-selection-results.md) and the upstream generated drawings. In a fresh output study with those dependencies, run the fixed 16 first, then all 500. Keep raw rows and caches in the private study root. The two execution alternatives are frozen independently of the follow-up Priority experiment.

```bash
set -e
export CUDA_VISIBLE_DEVICES=""
twice scripts/context_kernel.py "${d[@]}" "$paired" "$star"
twice scripts/grade_context_kernel.py "$star" "$paired" "$refs"
twice scripts/context_errors.py "$star" "$paired" "$refs"
twice scripts/context_priority.py "${d[@]}" "$paired" "$star"
twice scripts/grade_context_priority.py "$star" "$paired" "$refs"
twice scripts/project_context_kernel.py "$star"
twice scripts/verify_context_kernel.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_context_kernel.py "$star"
nice -n19 "$py" -B scripts/context_intersections.py "$star"
```

For an existing study, run the checks alone from the repository root.

```bash
for script in grade_context_kernel context_errors grade_context_priority
do
  nice -n19 "$py" -B "scripts/$script.py" "$star" "$paired" "$refs" --published
done
nice -n19 "$py" -B scripts/summarize_context_kernel.py "$star" --published
nice -n19 "$py" -B scripts/context_intersections.py "$star" --published
python -B scripts/plot_context_priority.py
python -B -m pytest -q -p no:cacheprovider tests/test_published_context.py
```
