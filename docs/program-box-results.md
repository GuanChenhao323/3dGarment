# Can one set of instructions work across similar garments?

[Prediction protocol](program-boxes.md) · [Decoder](../scripts/predict_program_boxes.py) · [Independent grading](../scripts/grade_program_boxes.py) · [Counts](../reports/boxprog_counts.csv) · [Paired changes](../reports/boxprog_effects.csv)

**Stop expanding this image retrieval method.** Whole gained eight complete
programs and lost four relative to Typed, but both the shifted-image and
uniform controls recovered more programs. The predicted instructions
were evaluated before projection. No new verification, draping or
fabrication claim follows from this screen.

## Decision on a generated drawing

The Joint Free generator produced all outlines and pairs from each image.
We selected training records containing every generated local stitch option.
Extra joins elsewhere in a training garment were allowed. The index uses
the generator's named panel slots, which limits transfer. Of 500 drawings,
421 had a common record and 19 of those had only one. Whole, Separate,
Shift and Uniform retained Typed on the other 79. Each method was evaluated
against the same 10,138 matched reference joins. The 319 incomplete
correspondences remained failures for the whole-program endpoint.

Each training record defines an acceptable interval at every generated
address. For a gather with ratio r and training receiver length L, its
half-width is approximately 3r/L. For an ease allowance e the half-width
is approximately 3(1 + e)/L. We apply the inward guard and emitter limits
in the protocol. Different types or donors are incompatible. A set of
records admits one common program if every pair is compatible, since in
each dimension the greatest lower bound must lie below or at the smallest
upper bound. Whole searches for a maximum-weight clique among up to 64
training records. Separate maximizes coverage at each address on the
same records. Each amount remains free to differ across seams.

| Reader | Right type | Also right side | Also within 3 mm | Whole program /500 | Unfamiliar /111 |
|---|---:|---:|---:|---:|---:|
| Typed | 9,486 | 9,363 | 8,594 | 94 | 4 |
| Mode | 9,163 | 9,084 | 8,452 | 89 | 4 |
| Separate | 9,254 | 9,111 | 8,534 | 95 | 5 |
| Whole | 9,222 | 9,084 | 8,480 | 98 | 5 |
| Shift | 9,136 | 8,999 | 8,471 | 99 | 4 |
| Uniform | 9,158 | 9,020 | 8,532 | 100 | 5 |

Whole and Separate disagreed on 191 drawings. Whole gained three programs
and lost none against Separate, while losing 54 individual requests net.
Relative to Typed the program change was +0.80 percentage points, with
a paired 95% interval of −0.22 to +1.91 from 10,000 resamples of the 325
reference contour groups. Relative to Uniform the change was −0.40
points [−1.16, +0.40]. Uniform uses a seeded subset when there are more
than 64 records. All four readers can retain Typed amounts inside the chosen
interval, so swapping the query measures the additional retrieval signal.
No arm recovered a complete program on the 42 novel panel multigraphs.

## Where the method loses support

![Training support and paired image ranking](../paper/program_boxes.svg)

The [support audit](../reports/boxprog_support.csv) uses reference
declarations only after the predictions are sealed. Six of 181 complete
drawings lacked common records and four succeeded using Typed. Of the
other 175, allowing a separate compatible training record per seam permits
146 successes. Requiring a single compatible record leaves 130. The first
64 retain 124, and at least one winning record supports 100. A common
point across all winning records still exists for 95. The actual output
succeeds for 94, yielding 98 with fallback. Each bound allows choosing a
point with the answer in hand. The greatest opportunity after the cutoff
is selecting the right records. Changing only the last numerical readout
within the winning intersection could add at most one program here.

## What the image ranking can tell us

[Exchange protocol](program-box-exchange.md) · [AUC measurements](../reports/boxprog_exchange.csv) · [Matched comparison](program-box-amount.md) · [Conditional measurements](../reports/boxprog_amount.csv)

On each supported complete drawing, label a training record positive
when its intervals intersect the reference requirements at every stitch.
Measure how often a positive has higher feature cosine than a negative,
counting ties as half. Compare the input against every other development
image with identical generated structural choices. Compute the peer mean
within each recipient before averaging recipients. The paired intervals
resample generated plans. All tests are exploratory.

For type and donor alone, 84 recipients had both positive and negative
records and at least one peer. The input ranked compatible records above
incompatible ones 51.97% of the time, against 49.26% with peers (difference
+2.72 points [0.86, 5.32]). With amounts included, only 58 recipients
qualified, yielding 52.45% versus 50.00% (+2.45 [−0.44, 6.23]).

We then compared the same 37 recipients across 14 generated plans with
259 ordered peer substitutions. Restricting negatives to records with correct
roles but incompatible amounts gave 48.84% versus 48.10% (+0.75 points
[−3.99, 9.17]). Using the same positives with a type or donor disagreement
as the negative gave +1.74 points. The difference in effects was +0.99
points [−5.29, 5.63]. The data do not establish a difference in visual
predictability between roles and amounts. This is a test of the frozen
feature cosine on a small selected subset. It cannot show that numeric
requirements are invisible in the rendered garment.

## Replay

Use the [private paths](typed-links-results.md#replay), archived Typed
transfer, neutral grade and forest verification. The pilot ranks are
001–008 and 113–120. Run in dependency order with CPU threads limited to
one. The first two commands generate then grade. Subsequent audits use
reference information. The three feature-consuming audits also need the
training records to reconstruct the intervals. Keep intermediate files
and sample identities in the private root.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/predict_program_boxes.py "${d[@]}" "$paired" "$star"
twice scripts/grade_program_boxes.py "$star" "$paired" "$refs"
for s in audit_program_boxes exchange_program_boxes conditional_box_ranking
do
    twice scripts/$s.py "${d[@]}" "$paired" "$star" "$refs"
done
python -B -m pytest -q -p no:cacheprovider tests/test_program_boxes.py
python -B scripts/plot_program_boxes.py
```

Add `--published` to the grader and each audit instead of using `twice`
to verify the tables against an existing archive. Count columns refer to
designs except for individual command totals. Rates ending in ppm are
fractions multiplied by one million. The hit contrast in the paired table
is the difference in mean number of correct stitches per garment multiplied
by one million.
