# Unseen panel multigraphs across all 500 designs

The [full inventory test](full-incidence.md) reproduced the training membership of every previously labelled target. Eight of the first 112 also had new panel multigraphs. This brings the total to 42. We preserve the 34-case historical stratum in the original tables. The 42 are a subset of the 62 new sewn orders and 111 new signed contours. Training novelty does not establish that a garment is outside the component library.

| Target group | Designs | Generated novel | Correct graph | Correct oriented order | Exact contour | Complete Separate | Verified Separate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Novel, ranks 1–112 | 8 | 6 | 3 | 2 | 2 | 0 | 0 |
| Novel, ranks 113–500 | 34 | 14 | 3 | 2 | 2 | 0 | 0 |
| Novel, pooled | 42 | 20 | 6 | 4 | 4 | 0 | 0 |
| Familiar | 458 | 18 | 310 | 297 | 173 | 184 | 115 |

Of 38 generated multigraphs outside training, six matched the target. For 19 novel targets the panel count was wrong. A further 15 missed the stitch count and two missed the degree multiset. Neither Interval nor Separate obtained complete geometric correspondence even on the four exact contours. Graph equality alone leaves the panel coordinates unconstrained.

[Training support](../reports/full_incidence.csv) shows a different partition. Just one novel target used a new panel count. Four others used a new pair of totals. Of the remaining 37, 31 had a new degree multiset and six had new incidence despite familiar degrees. Test how much is recoverable by [conditioning on counts](count-conditioning.md) while keeping all local logits fixed.

```bash
check=(nice -n19 "$py" -B scripts/full_incidence.py "$data" "$root" "$paired" "$refs")
"${check[@]}" --first
"${check[@]}"
"${check[@]}" --published
```

## Can existing predictions cover the missing designs?

We rechecked the [five image planners](plan-rule-outcomes.md) against the same 42 novel targets after completing the missing labels. Joint, Half, Conditional, Weight and Degree recovered 6, 6, 8, 6 and 5 multigraphs. Their union contains nine correct multigraphs, six correct oriented orders and four correct signed contours. Only 13 targets have any proposal with both counts correct. None of the 210 outputs has a complete geometric assignment. This post hoc union permits a different model on every design and for every metric. It bounds reranking within this particular set of predictions.

[Planner counts](../reports/novel_planners.csv). Reproduce from the sealed scores using `python -B scripts/novel_planners.py "$root" --first` and then `python -B scripts/novel_planners.py "$root" --published`.

## Why the four exact contours still fail

For the four Joint outputs with exact signed topology, [assignment and length checks](../reports/novel_exact.csv) found three simultaneous problems. All four methods in this diagnostic use the same predicted topology. These are four designs, with repeated measurements.

1. Both before and after projection, a complete correspondence would increase the minimum panel matching cost on every drawing. Resolving ties or changing only the edge assignment cannot recover the joins at that cost.
2. On each initial drawing, every cyclic sewing map preserving the partners and flips has at least one reference seam excluded by the relaxed 10 mm endpoint bound. Moving vertices with the fixed curve parameterization cannot meet all these requests within budget.
3. No such map recovers the entire program under any of the four readers. The result is conditional on the same predictions, including the common gather predictions for Interval and Erase.

Reproduce from the sealed allocation and inventory records. Start with the first eligible drawing, then check all four.

```bash
review=(nice -n19 "$py" -B scripts/novel_exact.py "$root" "$paired" "$refs")
"${review[@]}" --first
"${review[@]}" --published
```
