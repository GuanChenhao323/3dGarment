# A larger training margin did not recover more unfamiliar panel graphs

[Protocol](switch-margin.md) · [Training](../scripts/train_switch_margin.py) · [Generation](../scripts/plan_switch_margin.py) · [Checks](../scripts/grade_switch_margin.py) · [Counts](../reports/switchmargin_scores.csv) · [Paired changes](../reports/switchmargin_effects.csv)

On 128 training examples, disabling the additional loss reproduced every epoch loss and every parameter of the archived three pilot models. For the 10,000-example run, the first epoch's batches gave 73,814 feasible replacements on 8,157 examples with 1,848,380 changed local choices in total across these alternatives. We used the same replacements in all three fits. The remaining examples contributed the original loss. We did not add test-time search or retrieve drawings.

In Typed the number of training examples with a positive violation during an epoch fell from 6,251 to 937. The mean maximum violation fell from 20.32 to 0.64. Shuffled fell from 6,257 to 896 active examples, Marginal from 6,245 to 923. These are measurements during optimization. They do not establish generalization.

## Held development images

All six planners produced valid plans on all 500 images. We rechecked the original structures and ordered program outcomes against their independent archives, case by case. Here "order" includes flips and ignores subdivisions of unsewn edges. "Full" requires the same order, types, directions and 3 mm requests under one correspondence.

| Training | Graph / 500 | Order / 500 | Full / 500 | Graph / 111 | Graph / 42 | Order / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Typed | 308 | 296 | 113 | 29 | 5 | 4 | 0 |
| Typed + margin | 317 | 301 | 113 | 31 | 5 | 3 | 0 |
| Shuffled | 314 | 303 | 98 | 31 | 6 | 5 | 0 |
| Shuffled + margin | 319 | 309 | 98 | 32 | 6 | 5 | 0 |
| Marginal | 325 | 308 | 107 | 35 | 8 | 7 | 0 |
| Marginal + margin | 318 | 306 | 108 | 33 | 7 | 6 | 0 |

The primary comparison recovered one new graph and lost one among 42 designs, a net difference of zero (paired image interval −7.14 to +7.14 percentage points). It also lost one oriented order there. On all 500, Typed gained 27 graphs and lost 18 (+1.8 points, image interval −0.80 to +4.40, graph interval −0.83 to +4.54). Six new full passes offset six losses. The new Typed result also fell below both modified controls on graph recovery. We therefore stop at seed 1212. Neither a general advantage of the margin nor a structural advantage of operation supervision follows from these results. We did not evaluate continuous geometry or assembly in this screen.

## Replay

Use the [Typed paths and twice helper](typed-links-results.md#replay) with the existing interval grades. On a fresh study run the following commands in order.

```bash
twice scripts/train_switch_margin.py "${d[@]}" "$paired" "$star"
twice scripts/check_switch_margin.py "${d[@]}" "$paired" "$star"
twice scripts/plan_switch_margin.py "${d[@]}" "$star"
twice scripts/grade_switch_margin.py "$star" "$paired" "$refs"
```

The [independent menu check](../scripts/check_switch_margin.py) reconstructs every training substitution and validates the complete binary assignment against every decoder constraint. For an existing study repeat the check and use the last two programs once with `--replay` and `--published`, respectively. The full receipts begin 501224c3, 634a2fb8 and 483afbe1 for fitting, generation and evaluation.
