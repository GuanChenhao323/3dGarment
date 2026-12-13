# What can a lookup recover before panel closure?

The [fixed-start comparison](action-lookup.md) found that a training table explained all 21 verification gains from replacing equality projection with predicted seam programs. In the [earlier closure experiment](geometry-controls.md), the program also influenced the drawing before the final projection. Here we give the same opportunity to a structural lookup.

## Design

All methods receive the same 500 development images. The Plain model produces every panel action, stitch address, free vector and curve control. The lookup receives only the generated actions. An image can still affect its output through these actions. The 10,000 training programs supply the same kind of supervision as the learned head. This isolates the need for a learned readout, while keeping explicit relations available to both.

* **Backoff** looks up a complete normalized action sequence and stitch slot, using a local context key for unseen sequences. **Local** always uses the context key. Both choose the most common role and a median training ratio for that donor. Missing keys request equality.
* **Separate** is the original image-conditioned signed material head. **Fixed** controls force each predicted gather to 1.1 while keeping that method's roles and donors.
* **Equal** uses equality for every seam. **Post** omits joint length adjustment during closure and requests equality in the final projection.

The [drawing code](../scripts/draw_structural_closure.py) checks the original lookup key and support and replays the Free vectors. Every intervention before closure uses orthogonal projection of the two predicted lengths onto the requested ratio, followed by the same two passes of panel closure. The final solve can then move each vertex by up to 10 mm in L1 from its own closure. The earlier motion has no such bound. Identical programs reuse the original results. In total 955 distinct additional programs require fresh evaluations across the 500 designs.

The [grader](../scripts/grade_structural_closure.py) independently rematches changed drawings, including after projection. We keep all 15 image generation rejections. We count errors separately on the 8,983 fixed Prior matches and successful directed nonmodal gathers on 986 of those matches. This anchor differs from the Free anchor used to evaluate [candidate selection](ratio-selection.md). The primary comparison is Separate versus Backoff. We measure intersections of gains and losses relative to Equal on the same designs.

## Results

| Method | T2 | Verified | Exact and verified | Fixed errors | Nonmodal hits | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Post | 103 | 63 | 38 | 1,909 | 0 | .7022 | .7158 |
| Equal | 242 | 92 | 56 | 1,095 | 0 | .6885 | .7134 |
| Separate | 179 | 111 | 78 | 978 | 142 | .7012 | .7127 |
| Backoff | 181 | 108 | 75 | 1,149 | 25 | .6953 | .7102 |
| Local | 184 | 113 | 78 | 1,108 | 34 | .6918 | .7044 |
| Backoff fixed | 181 | 107 | 74 | 1,140 | 14 | .6923 | .7061 |
| Separate fixed | 178 | 110 | 77 | 1,090 | 17 | .6938 | .7073 |

Relative to Equal, Separate gained 25 verified designs and lost six. Backoff covered 24 of those gains, gained one other and lost nine. Of the six Separate losses, five were also lost by Backoff. Consequently Separate wins five and loses two directly against Backoff. The paired difference in verification is +0.6 percentage points (95% interval −0.4 to +1.6). T2 alone changes by −0.4 points (−2.4 to +1.6). Local verified 113 designs, two more than Separate. These data cannot establish that a learned relation head is needed for higher whole-design verification.

At fixed matched addresses, Separate reduces errors by 0.342 per input relative to Backoff (95% interval 0.220 to 0.474 fewer). Correct donor and tolerance passes for nonmodal gathers increase by 0.234 per input (0.146 to 0.332). The mean IoU difference is +.005904 (.004137 to .007789). The pair F1 difference of +.002550 (−.006032 to .011136) remains uncertain.

### Role versus amount

With Separate's donors held fixed, using its predicted ratios instead of 1.1 adds 125 directed passes across the 986 nonmodal matches. Fifty-three designs improve and four worsen. Mean IoU improves by .007449 (.005553 to .009412). The number of verified designs increases by just one. This intervention changes both the length allocation and the final solver requests. It cannot by itself establish where the amount information comes from or whether program labels outperform geometric training labels.

On 111 targets whose exact contour graphs were absent from training, Separate and Backoff verify the same four. Separate has 238 errors on 2,156 pinned matches versus 293 for Backoff. Of 239 nonmodal gathers it hits 31 versus two. An unseen target can still produce a familiar graph. Target novelty alone is insufficient evidence for generating new structures.

## Reproduction

Reuse [geometry controls](geometry-controls.md#reproduction), the [action lookup archives](action-lookup.md#reproduction) including L/blind, and the original paired data variables and run_both helper. Choose a fresh C directory in the server home.

```bash
set -e
run_both scripts/draw_structural_closure.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F/draw" "$G/draw" "$L/blind" "$C/draw"
run_both scripts/grade_structural_closure.py "$PAIR" "$REF" "$H/grade" "$F/draw" "$F/grade" "$G/grade" "$C/draw" "$C/grade" --workers 2
cmp reports/structural_closure.csv "$C/grade/all/closure.csv"
cmp reports/structural_closure_pairs.csv "$C/grade/all/paired.csv"
cmp reports/structural_overlap.csv "$C/grade/all/overlap.csv"
PYTHONPATH="scripts:." python -B -m pytest -q -p no:cacheprovider tests/test_structural_closure.py tests/test_structural_closure_tables.py
```

The outputs are [scores](../reports/structural_closure.csv), [paired contrasts](../reports/structural_closure_pairs.csv) and [overlap counts](../reports/structural_overlap.csv). Intervals use 10,000 paired resamples by design with seed 1212 and one trained model per method. The tests and intervals are exploratory. No reserved input is used.

## Did the generator recover new structures?

After the main comparison we [crossed target and output novelty](../scripts/audit_closure_support.py). The inventory consists of the 10,000 training graphs. The exact key preserves cyclic succession within each panel, stitch partners and orientation. Panel names, panel ordering, cyclic starting point and geometry do not affect it. A second key merges runs of consecutive unsewn edges into one, which discounts novelty arising solely from extra subdivisions. This differs from the existing new_order group that removes all unsewn edges. All programs in the present comparison share the generated graph.

| Reference key absent from training | Targets | Rejected | Output seen | Output unseen | Recovered target key | Recovered and verified by Separate |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 111 | 11 | 61 | 39 | 2 | 1 |
| Merged runs | 63 | 8 | 33 | 22 | 1 | 0 |

Only one of the four verifications on the 111 unseen targets also recovers the exact target graph. Two use graphs present in training and one uses a different unseen graph. After merging free runs, none of the 63 unseen targets is recovered and verified simultaneously. A matched stitch set can coexist with a different boundary discretization or ordering.

Among the 39 cases with both graphs unseen, Separate produces 65 violations on 801 pinned matches and 14 correct directed passes on 71 nonmodal gathers. Backoff produces 89 violations and one such pass. There are 14 designs with fewer violations under Separate and two with more. Among the 22 cases where both graphs are unseen even after merging free runs, violations are 39 versus 53 on 398 matches. Nonmodal hits are eight versus one on 41 matches. These conditional improvements on partial matches give no evidence that a new target was fully reconstructed. Training novelty also does not imply absence from the underlying drafting library.

To reproduce this [cross-tabulation](../reports/structural_support.csv), set N to a fresh output directory under the server home, keeping C and the other variables as above. The support table records sums for the two columns in parts per million. Divide by the number of designs in the cell before converting to mean scores.

```bash
run_both scripts/audit_closure_support.py "$PAIR" "$REF" "$H/draw" "$C/draw" "$C/grade" "$N"
cmp "$N/all/support.csv" reports/structural_support.csv
python -B -m pytest -q -p no:cacheprovider tests/test_closure_support.py
```
