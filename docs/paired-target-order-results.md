# S326. Target order flips the comparison with lookup on an independent drawing

[Protocol](paired-target-order.md) · [All scores](../reports/paired_order_scores.csv) · [Paired comparisons](../reports/paired_order_differences.csv)

On the same 500 development images, Program with emitted instructions passed T2 on 28 more designs than raw Geometry in the original order and 30 more in reverse. Relative to the training-only lookup on Geometry, the difference moved from one fewer to two more. Both counts are small enough for the direction to depend on a change in the evaluator alone.

| Generator and action | Rejected | Complete | T2 | Complete T2 |
|---|---:|---:|---:|---:|
| Geometry raw | 26 | 141 → 120 | 80 → 74 | 64 → 58 |
| Geometry equality | 26 | 141 → 120 | 102 → 95 | 68 → 59 |
| Geometry lookup | 26 | 141 → 120 | 109 → 102 | 81 → 73 |
| Program equality | 32 | 126 → 108 | 96 → 91 | 61 → 57 |
| Program lookup | 32 | 126 → 108 | 104 → 100 | 76 → 72 |
| Program emitted | 32 | 126 → 108 | 108 → 104 | 78 → 75 |

Each arrow runs from stored to reversed target enumeration. We regraded existing generations, with unchanged projections, references and stitch order. The raw transfer trace changed on 192 Geometry images and 193 Program images. Every condition lost passes and gained none. Complete requires all reference stitches to be matched in a nonempty bijection. T2 keeps equality for unmatched seams and requires at least one match. Complete T2 requires both.

## What changed in the paired comparison?

Relative to raw Geometry, Program gained 37 and lost 9 in stored order, then gained 36 and lost 6 in reverse. Seven paired T2 outcomes changed, four of which changed the paired difference. Relative to lookup on Geometry the counts went from 19 gains and 20 losses to 18 and 16. Eight pairs changed and five changed their difference. Complete T2 also switched sign against this comparator, from −3 to +2.

When both policies used the Program drawing, emitted instructions beat lookup by four T2 passes in both orders. Two paired differences still changed. The same-drawing contrast probes instruction choice. Comparing independent drawings combines generation and instruction choice. The reversal diagnoses scoring sensitivity on development inputs. We retain the registered original order for all reported primary outcomes. [The next diagnostic](paired-order-margins.md) integrates over a specified set of ties without choosing the order by its score.

## Reproduction

Use the private validation, draw, lookup, refs and head paths and Python environment in the [paired fallback study](t2-8b-results.md#reproduction). From a fresh study directory run the pilot and full cohort. With a sealed archive only the last line is needed to check the original inputs, cases and published aggregate bytes.

```bash
C=(taskset -c 27 nice -n19 "$py" -B scripts/paired_target_order.py "$validation" "$draw" "$lookup" "$refs" "$head")
"${C[@]}" --first
"${C[@]}"
"${C[@]}" --published
```

Code 11279c79, pilot a946c421, full d9c9ebccd8063aec9c723e3b32736c83cc5e1f353d018d384095497328d25559.
