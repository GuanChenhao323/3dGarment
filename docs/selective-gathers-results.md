# When to execute gathers in a generated drawing

[Protocol](selective-gathers.md) · [Blind choices](../scripts/selective_gathers.py) · [Score replay](../scripts/grade_selective_gathers.py) · [Cross-generator controls](../scripts/compare_selective_geometry.py)

The [ablation](exempt-seams-results.md) found only one additional verification when we executed gathers on top of equalities and ease, with 123 more newly failing seams in aggregate. We asked whether predicted information could identify safe opportunities to apply those requests. All results concern the same previously analyzed 500 development images.

## Whole-drawing decisions

For each generated drawing the two candidates start from exactly the same vertices. Full solves all emitted requests. Add ease solves equalities and ease and omits gathers. Agreement, the primary rule, uses Full when every emitted gather has the same donor and address in the training lookup. It ignores the lookup ratio. Feasible uses Full if its nonempty program satisfies all its own directed tolerances within 3 mm. Both requires both checks. A failed check selects Add ease. No rule accesses a reference or splices vertices. An implementation can decide Agreement before solving. Feasible and Both can cost two solves. We reused the sealed projections, so these results do not measure runtime.

Of 500 images, 32 generations were rejected and 308 produced at least one gather. In 270 cases the two candidate layouts differed. On these 270, Agreement used Full 120 times, Feasible 33 times and Both 26 times. Rejections remained in all denominators.

![Newly failing seams and affected designs by decision rule](../paper/selective_gathers.svg)

| Candidate or rule | Repaired | Newly failing | Designs with new failures | T2 | Verified | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 332 | 140 | 42 | 108 | 76 | 0.6712 | 0.6105 |
| Agreement | 340 | 26 | 16 | 110 | 76 | 0.6720 | 0.6119 |
| Feasible | 342 | 24 | 16 | 110 | 76 | 0.6723 | 0.6139 |
| Both | 340 | 20 | 14 | 111 | 76 | 0.6723 | 0.6139 |
| Add ease | 335 | 17 | 12 | 110 | 75 | 0.6724 | 0.6135 |

All three [rules met the screen](../reports/selective_decision.csv). They preserved the exact set of 76 Full verifications, retained at least as many T2 passes and more than halved new seam failures. Agreement reduced the mean number of newly failing seams by 0.228 per scheduled design (95% paired design interval 0.128 to 0.342). Both reduced it by 0.240 (0.138 to 0.356). Compared with Full, Both reduced the number of harms on 32 designs and increased it on five. The net gain of 120 seams does not mean that every previously passing seam was preserved.

Most of the reduction occurred on the 342 accepted drawings with incomplete initial correspondence. Full produced 122 new failures there and Both produced 13. Among 126 completely matched designs those counts were 18 and seven. Only a completely matched design can verify. The [score strata](../reports/selective_scores.csv) use correspondence after decisions were sealed.

## What the surviving gains mean

Compared with Add ease, Both gained one verification, repaired five more seams and introduced three more failures on two designs. The mean change in new failures was +0.006 per design (0.000 to 0.016). T2 gained one and lost none. The [effect table](../reports/selective_effects.csv) reports paired resampling at seed 1212. For repair and harm columns higher and lower refer to the number of designs whose counts rose and fell, respectively. Mean differences and interval limits are multiplied by one million.

All five verification gains of Full over the equality mask satisfied their own emitted program. Only two recovered the whole reference program within the instruction tolerances. The single gain over Add ease met both conditions. See [instruction recovery](../reports/selective_changes.csv) and [exact tests](../reports/selective_exact.csv). With one discordant design against Add ease the exact two-sided probability is 1.0. These results support limiting damaging movement on this development set. They give very little evidence for an advantage of executing gathers over simply skipping them.

## Paired image controls

The [same-image comparison](../reports/selective_geometry.csv) includes both constant policies and all three selectors. The [Geometry adapter](paired8-results.md) generates its own contours and stitches from each image. Its Procedure control uses the training lookup. All three selectors and Geometry with Procedure verified 76 designs each, sharing 61 and exchanging 15 each way (difference 0.0 percentage points, 95% interval −2.2 to +2.2). Both gained 21 and lost 19 T2 passes against that control (+0.4 points, −2.0 to +2.8). Its mean IoU was lower by 0.007822 and stitch F1 by 0.012798. Both intervals include zero. Against Geometry with equalization, Both gained 28 and lost 17 verifications (+2.2 points, −0.4 to +4.8).

The two generators start from different stitch graphs, so raw counts of matched repairs do not share a denominator across generators. The cross-generator comparison also lacks a symmetric selective fallback on Geometry. It cannot establish that one encoding generalizes better. The independent transfer itself is incomplete for 342 accepted Program drawings. Improving how the generator recovers panels and their pairings is more consequential for verification than tuning the selector to a single additional gather.

## Replay

Use the environment, `twice` function and paths in the [partial execution replay](exempt-seams-results.md#replay). On a fresh run, make the blind choices, replay their grades and align each with the original Geometry output. For sealed archives run only the published checks and plot.

```bash
twice scripts/selective_gathers.py "${args[@]}"
twice scripts/grade_selective_gathers.py "$star" "$addr/grade/generated"
twice scripts/compare_selective_geometry.py "$star" "$addr/grade/generated"
for script in grade_selective_gathers compare_selective_geometry; do
    nice -n19 "$py" -B "scripts/$script.py" "$star" "$addr/grade/generated" --published
done
"$py" -B scripts/plot_selective_gathers.py
```

The [daily log](../reports/daily/2026-12-19.md) records the commits and receipts. The selectors were defined after inspecting the earlier aggregate results. No new model fit or reserved test output enters this analysis.
