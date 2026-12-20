# Local conflicts and the ranking of complete sewing programs

[Protocol and derivation](port-prices.md) · [Training](../scripts/train_port_prices.py) · [Plans](../scripts/plan_port_prices.py) · [Scores](../reports/price_scores.csv) · [Paired effects](../reports/price_effects.csv) · [Panel sets](../reports/price_rosters.csv)

**Keep the original planner.** Across 500 inputs we recovered six more
panel graphs net with image-specific score transfers. Complete programs
remained at 113. On the 42 previously unseen panel multigraphs, the new
planner recovered six graphs against five with the original and seven
with a batch-level transfer. It failed the development gate. We did not
expand to more seeds or draw and solve new coordinates for these plans.

## Where the extra graphs went

The study compares seven classifiers at seed 1212. We replayed three
archived models and trained four new ones. Every new classifier retains
the same inputs, architecture, vocabulary, optimizer, initialization and
18-epoch order. During training a pair of local decisions can exchange
logit mass if they touch the same edge position. The contribution of
such a transfer to a feasible program is zero. This changes the loss
through the local normalizers and can change what the weights learn.
The decoder receives the original network output without any price
correction. Each prediction selected its own masks, partners, directions
and program. The marginal model pools over operation alternatives and
uses training modes for instructions. All methods generated every plan.

| Training | Graph /500 | Sewn order | With flip | Types | Donors | Full | Graph /111 | Full /111 | Graph /42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Typed | 308 | 305 | 296 | 212 | 199 | 113 | 29 | 2 | 5 |
| Image-specific Typed | 314 | 310 | 303 | 207 | 197 | 113 | 34 | 4 | 6 |
| Batch Typed | 315 | 310 | 303 | 212 | 199 | 114 | 33 | 4 | 7 |
| Image-specific Shuffled | 315 | 313 | 306 | 146 | 134 | 100 | 34 | 2 | 6 |
| Image-specific Marginal | 324 | 322 | 309 | 165 | 158 | 107 | 34 | 1 | 7 |

The operation tests require a common oriented cyclic correspondence
of sewn positions, allowing panel renaming and skipping free subdivisions.
Full includes the independent 3 mm amount check. No plan on the 42 passed
all tests. The [stage audit](../reports/price_stages.csv) separates changes
of graph from changes on shared graph hits. Of 23 graphs gained relative to
original Typed, 20 preserved order and flips, six recovered all types and
two passed every instruction. Among 17 graphs lost, three previously
passed every instruction. On the graphs both models got right, the
new method added three complete programs and lost two. This accounts
for the five gains and five losses overall.

Over original Typed, the paired graph change was +1.20 points (95%
interval −1.25 to +3.72) and the complete-program change was zero
(−1.27 to +1.24). Over image-specific Marginal, Typed gained 11 complete
programs and lost five (+1.20 points, −0.40 to +2.81), while losing ten
graphs net. The 111-design and 42-design cohorts are nested development
subsets. Neither represents independent external designs.

## Why fewer local conflicts would be insufficient

[Named changes](../reports/price_conflicts.csv) · [Invariance check](port-price-invariance.md) · [Fixed-score results](../reports/price_invariance.csv)

| Model | Raw endpoint conflicts | Raw named hits | Restored | Lost | Final hits | Mean named score gap |
|---|---:|---:|---:|---:|---:|---:|
| Original Typed | 3,098 | 9,471 | 616 | 427 | 9,660 | 23.34 |
| Image-specific Typed | 3,391 | 9,514 | 592 | 415 | 9,691 | 23.31 |
| Batch Typed | 3,319 | 9,499 | 655 | 384 | 9,770 | 23.34 |
| Image-specific Marginal | 3,250 | 9,629 | 622 | 430 | 9,821 | 24.22 |

There are 14,266 target stitches. The margin can be computed on the
495 designs with a feasible named target in the training menu. On the
42 novel graphs, image-specific Typed gained 12 raw named hits but
lost nine final hits net. Its cover restored 114 and lost 58 compared
with 122 and 45 for original Typed.

In a post hoc check we held every classifier fixed and shifted its
scores using one price per edge position. The total score change for
a selection x is −λᵀAx, where Ax is its vector of endpoint imbalances.
Thus any two feasible plans retain their relative score, including ties.
On the 500 original Typed predictions the independent conflict sum fell
from 3,098 to 2,874 after one step and to 1,666 after 20. The number
of locally balanced designs rose from 174 to 231. The sum of the gaps
between the independent upper bounds and the chosen scores fell from
1,361.20 to 717.43. This is a change in the tightness of the bound.
Every stored incumbent passed the feasibility and score checks on all
seven models. The 1,432-unit change within one model exceeds the 293-unit
raw conflict difference between the two training runs. It gives no
reason to select a planner using conflict count alone.

## What the diagnostics measure

The [conflict audit](../scripts/audit_port_prices.py) reads the saved logits
after pooling operation alternatives. It sums the absolute difference
between panel and pair probabilities over all edge positions. It also
compares the independent local winners with the exact-cover result.
A missing endpoint means a panel marked it sewn and no chosen bundle
used it. Excess counts every unit of bundle use beyond the panel mask.
Agreement at every address need not satisfy the global length limit
or the nonempty-stitch requirement.

For join-level changes we use the original named pairs of edge addresses
and physical flip. Operand serialization is ignored. We count correctly
restored stitches and previously correct ones removed during decoding.
The mask and pair columns instead count entire local decisions, preserving
serialization. A named reference margin is the selected score minus the
score of the reference's exact local options when all are present and
jointly admissible. Use the available count as denominator. This margin
depends on logit scale. A slot permutation can be wrong by this criterion
and still pass the independent anonymous graph check.

## Reproduction

Use the training, image and reference paths in the
[Typed setup](typed-links-results.md#replay) after running the original
Typed and interval studies. Keep one CPU thread. Retain training records,
weights, logits, generated stitches, control outputs and individual grades
in the private study root.

```bash
export CUDA_VISIBLE_DEVICES=""
"$py" -B -m pytest -q -p no:cacheprovider tests/test_port_prices.py
twice scripts/train_port_prices.py "${d[@]}" "$paired" "$star"
twice scripts/plan_port_prices.py "${d[@]}" "$star"
twice scripts/grade_port_prices.py "$star" "$paired" "$refs"
twice scripts/audit_port_prices.py "$star" "$paired" "$refs"
twice scripts/check_port_invariance.py "$star"
"$py" -B scripts/trace_port_prices.py "$star" "$paired" "$refs"
```

For a completed run pass `--replay` to the planner to compare every
generated case against the stored prediction. Run the grader, audit, invariance check and stage trace
with `--published` to check the aggregate files. The training pilot
reconstructs all original control parameter tensors and checks each
epoch loss. The grader rechecks the archived baseline scores on every
development design. The paired intervals use 10,000 resamples of images
or reference contour groups conditional on this fit.
