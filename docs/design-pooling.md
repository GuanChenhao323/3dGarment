# Does training on the worst seam make a whole drawing feasible?

The [previous diagnostic](plain-limits.md) found that, at the correct addresses on 111 unseen graphs, feasible designs fell from 104 to 18 after replacing the original geometry with predicted outlines. We test whether averaging penalties over seams hides the one obstruction that prevents a design from passing.

## What changes

We freeze the [Plain generator](part-auxiliary.md), including the image features, selected free-form action stream, partners, curve attributes, predicted roles and learned gather amounts. We replace only the coordinate model. The reference sewing program supervises training and independent evaluation. For the image-only comparison it never supplies a test-time action or a dimension. Each design keeps its original rank. Rejections remain in the denominator.

The [bounded objective](reachable-vertex.md) estimates the residual left after allowing the two ends of each edge to move independently. For length L and chord d, the relaxed length allowance is 2BL / ‖d‖₁ with B = 10 mm. Gradients through this allowance are stopped. We apply the directed equality, ease interval or gather ratio to the two length intervals, subtract the 3 mm tolerance and clamp at zero. The seam loss is smooth L1 (beta 0.1) on this excess divided by 120 mm. This relaxation ignores shared vertex and curve-interior restrictions. A zero penalty does not certify feasibility.

| Key | Coordinate supervision plus seam term | Weight |
|---|---|---:|
| paired | Coordinates alone | 0 |
| direct | Mean seam penalty with training allowance B = 0 | 0.25 |
| seam | Mean bounded penalty over all seams in a batch | 0.25 |
| design | Mean bounded penalty per design, then mean over designs | 0.25 |
| worst | Maximum bounded penalty per design, then mean over designs | 0.25 |
| scaled | Same maximum with reduced weight | 0.025 |

All arms have the same 10 mm projection budget, including the two archived controls. The first eight drawing checks replay the full pipeline before extending it to all inputs. We compare the direct model weights and regenerate the direct output before reusing its archived scores. All new fits use seed 1212, the same Vertex initialization and batch order, AdamW (0.003, weight decay 0.01), cosine decay to 0.0003 and a gradient norm cap of 1. Each full epoch has 313 steps and 301,662 paired seams across 10,000 training designs. We train for 18 epochs on one CPU thread per fit.

The [dated plan](../reports/daily/2026-12-13.md) fixes worst versus seam as the primary contrast. In the 128-design pilot, first-epoch seam terms were 0.040747, 0.040607 and 0.396828 for seam, design and worst. We added scaled after observing training losses and before inspecting the 500-design summary. This checks weight sensitivity. It does not equalize gradient norms.

![Image-only scores and a separate supplied-action check](../paper/design_pool.svg)

## Image-only generation on 500 development inputs

All arms reject the same 15 paths. The other 485 enter the solver. Complete requires matching all reference operations. Feasible checks the reference system transferred to that initial match under the same movement restrictions. Verified requires T2, complete coverage, directed reference residuals within 3 mm, a successful cut check and stable rematching. IoU and stitch F1 are post-projection means with zeros for failures. The [endpoint audit](intent-source-replay.md) explains why T2 alone can pass without complete coverage.

| Training | Complete | Feasible | T2 | Verified | Verified on unseen 111 | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| paired | 178 | 101 | 121 | 82 | 1 | 0.70545 | 0.71696 |
| direct | 177 | 129 | 163 | 106 | 3 | 0.70410 | 0.71262 |
| seam | 181 | 125 | 147 | 98 | 2 | 0.70469 | 0.71338 |
| design | 181 | 122 | 145 | 95 | 2 | 0.70445 | 0.71541 |
| worst | 177 | 108 | 137 | 81 | 1 | 0.69184 | 0.68913 |
| scaled | 187 | 120 | 148 | 96 | 3 | 0.70439 | 0.71242 |

**Primary result.** Replacing the seam mean with the per-design maximum gained two verified designs and lost 19, a change of −3.4 percentage points (95% interval −5.2 to −1.8). The change in T2 was −2.0 points (−4.2 to +0.2). Panel IoU fell by 0.01285 and stitch F1 by 0.02425. Even before projection, mean IoU fell from 0.70716 to 0.69577. Per-design absolute perimeter error rose from 9.18% to 10.10% among valid drawings. The lower weight recovered much of the loss, reaching 96 verified designs.

**Control.** Direct residual training gained 24 verified designs and lost none relative to coordinates alone (+4.8 percentage points, +3.0 to +6.8). Its IoU was slightly lower (−0.00135, −0.00225 to −0.00042). Both models receive the same predicted instructions at projection. This contrast measures a training effect conditional on that pipeline.

| Training | Matched seams | Over before | Fixed | Newly over | Over after |
|---|---:|---:|---:|---:|---:|
| paired | 8,961 | 5,850 | 4,274 | 74 | 1,650 |
| direct | 8,980 | 3,945 | 2,745 | 56 | 1,256 |
| seam | 9,047 | 5,612 | 4,178 | 76 | 1,510 |
| design | 8,998 | 5,594 | 4,162 | 63 | 1,495 |
| worst | 8,840 | 5,937 | 4,380 | 72 | 1,629 |
| scaled | 8,920 | 5,616 | 4,180 | 64 | 1,500 |

Each row follows its own matched seams through projection. Different drawings can induce different matches. Comparing fixed counts alone would reward worse starting geometry. The [main table](../reports/design_pool_500.csv), [family counts](../reports/design_pool_family_500.csv) and [weight sensitivity](../reports/design_pool_scale_500.csv) preserve denominators. On the 303 inputs with any reference gather ratio other than 1.10 after rounding to five decimals, no arm achieved whole-design verification. Only 60 to 68 of these designs had complete matching, depending on the arm.

Intervals in the [paired comparisons](../reports/design_pool_paired_500.csv) and [weight comparisons](../reports/design_pool_scale_paired_500.csv) resample designs with replacement 10,000 times (seed 1212). They describe sampling variability on a reused development set under one training seed. The additional contrasts are exploratory.

## Isolate geometry at known addresses

On the 111 unseen graphs we now supply the correct anonymous action order and partners. The model still draws the geometry. The evaluator uses the true edge addresses directly, bypassing geometric matching. This is a privileged diagnostic. All six arms generated all 111 drawings with the same 4,716 reference seams. No raw drawing satisfied every seam within 3 mm.

| Training | Mean maximum error (mm) | Raw violations | Blocked alone | Additional joint failures | Feasible | Feasible with predicted instructions | Mean absolute perimeter error |
|---|---:|---:|---:|---:|---:|---:|---:|
| paired | 136.138 | 3,618 | 99 | 3 | 9 | 5 | 6.00% |
| direct | 119.450 | 2,876 | 88 | 5 | 18 | 11 | 6.23% |
| seam | 117.726 | 3,487 | 94 | 6 | 11 | 5 | 6.13% |
| design | 116.050 | 3,524 | 98 | 2 | 11 | 5 | 6.12% |
| worst | 89.854 | 3,651 | 89 | 7 | 15 | 9 | 7.49% |
| scaled | 105.179 | 3,481 | 91 | 6 | 14 | 9 | 6.17% |

The [address table](../reports/design_pool_given_111.csv) partitions valid designs under the fixed-direction 10 mm model. An isolated obstruction rules out at least one seam independently. Joint failures appear when edges must share vertices and close panels. Feasible means the reference system admits a solution. The final feasibility count requires both reference and predicted constraints. The separate clean column checks cutting on one witness only. These counts do not imply that the blind solver found a solution.

The [paired diagnostic](../reports/design_pool_given_paired_111.csv) shows how a better maximum can coexist with poorer overall fit. Versus seam, worst reduced the maximum error on 92 designs, averaging −27.87 mm across all 111 (95% interval −37.34 to −19.75). Yet it added 164 violations, or 1.48 per design (0.95 to 2.01). Reference feasibility gained six designs and lost two (+3.60 percentage points, −0.90 to +9.01). Versus direct it gained one and lost four. Mean predicted perimeter divided by target perimeter fell from 0.9684 for seam to 0.9413 for worst. Reducing the weight brought that ratio back to 0.9714. The data are consistent with some shrinkage but do not identify its causal contribution.

Among the 93 unseen designs with any nonmodal gather, **none** of the six sets of predicted instructions were jointly feasible with the reference system, even given the correct actions. Direct had six feasible reference systems there. Coordinate changes alone left a separate instruction problem.

## Decision

Retain direct residual training as the coordinate control. Stop varying pooling and weight on the same vertex decoder. A smaller maximum missed the increase in the number of other unsatisfied seams, and the lower weight did not beat direct. The poor result on nonmodal gathers motivates a separate check of what can be learned from the inputs.

On the frozen 93 supplied-action designs, first measure whether predicted roles and amounts are compatible with the declarations **on the original geometry** under the same budget. Then substitute roles, amounts and ease separately. If compatibility largely returns with original geometry alone, prioritize a decoder that allocates shared lengths before placing vertices. If it stays low, identify which instruction substitutions restore it before designing a new geometry model. Count incompatible original patterns separately. Keep all target geometry and substitutions inside the diagnostic.

This is a training ablation on a frozen generator. The proposal's paired generator test on 2,000 inputs remains sealed. No physical validation was performed.

## Reproduction

Use the environment and archive variables from [vertex transfer](reachable-vertex.md), [action generation](part-auxiliary.md#reproduction) and [Plain replay](plain-limits.md), including the supplied-action checks. The five entries of `args` are features, paired data, serial checkpoint, Plain checkpoint and relation heads. Keep model files, caches, individual drawings and solutions under the server home directory. The commands below run sequentially with low CPU concurrency. The short training run is an interface check only.

```bash
set -e
P="$V/pool"
S="$P/scale"
mkdir -p "$S"
for part in small full; do
  flags=()
  if [[ "$part" == small ]]; then flags=(--small); fi
  "${py[@]}" scripts/train_design_pool.py "${args[@]}" "$P/$part" "${flags[@]}"
  "${py[@]}" scripts/train_scaled_worst.py "${args[@]}" "$P/$part" "$S/$part"
done
old=("$A/full/pred" "$Rcv/full/draw" "$V/draw")
"${py[@]}" scripts/draw_design_pool.py "${args[@]}" "$Q/pilot/vertex" "$Rcv/small/fit" "$P/small" "${old[@]}" "$P/pilot" --first --workers 2
model=("${args[@]}" "$Q/full/vertex" "$Rcv/full/fit" "$P/full")
for flag in --first ""; do
  "${py[@]}" scripts/draw_design_pool.py "${model[@]}" "${old[@]}" "$P/draw" --workers 2 $flag
  "${py[@]}" scripts/grade_design_pool.py "$PAIR" "$REF" "$Rcv/full/draw" "$V/draw" "$V/grade" "$W/replay" "$P/draw" "$P/grade" --workers 2 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/draw_scaled_worst.py "${model[@]}" "$S/full" "$A/full/pred" "$P/draw" "$S/draw" --workers 2 $flag
  grade=("$PAIR" "$REF" "$V/grade" "$W/replay" "$P/draw" "$P/grade" "$S/draw" "$S/grade")
  "${py[@]}" scripts/grade_scaled_worst.py "${grade[@]}" --workers 2 $flag
  "${py[@]}" scripts/grade_scaled_worst.py "${grade[@]}" --collect $flag
  "${py[@]}" scripts/check_pool_addresses.py "${model[@]}" "$S/full" "$PAIR" "$W/given" "$W/addresses" "$P/draw" "$P/addresses" $flag
done
```

The released tables correspond to `$P/grade/all`, `$S/grade/all_comparison` and `$P/addresses/all`. Pair tables give method minus control in millionths. For worst_um the paired effect is in millionths of a millimetre. Higher and lower refer to the numeric value, including errors. Run the following from the repository root using only those aggregates.

```bash
PYTHONPATH=scripts python -B -m unittest discover -s tests -p test_design_pool_tables.py
python -B scripts/plot_design_pool.py
```

The [follow-up experiment](incident-rules.md) separates instruction conflicts on the original outlines and tests the same neighborhood predictor on supplied and autonomous actions.
