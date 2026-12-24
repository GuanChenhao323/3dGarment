# Earlier gather instructions changed the starting drawing

[Timing protocol](closure-timing.md) · [Displacement protocol](closure-motion.md) · [Seams](../reports/closure_timing.csv) · [Transitions](../reports/closure_timing_pairs.csv) · [Motion](../reports/timing_motion.csv) · [Paired motion](../reports/timing_motion_pairs.csv)

Of 500 image inputs, 177 generated plans had the target discrete structure up to relabeling. We held the original [legal alignment](boundary-swap-results.md) fixed across the 3,927 seams. It uses reference geometry and may favor the original predictor. Every arm retained the Free vectors and predicted curves. Only Baseline uses predicted commands throughout. Late receives the reference commands for the final solve. Amount also supplies the correct ratios before closure on gathers already predicted at the correct address with the right donor. Gather supplies every reference gather before closure, treating other seams as equal. Full additionally uses directed ease intervals during closure. The sequence is ordered. The Gather increment includes ratios on newly corrected sites.

| Arm | All lengths before | All lengths after | Also cut after | Violations after | Cut failures | Mean peak shift (mm) | IoU | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 85 | 87 | 84 | 554 | 14 | 0.90 | .786571 | 14.364 |
| Late | 85 | 106 | 102 | 316 | 15 | 4.88 | .787421 | 14.285 |
| Amount | 120 | 133 | 126 | 159 | 15 | 11.65 | .787580 | 14.270 |
| Gather | 151 | 169 | 159 | 26 | 16 | 18.78 | .787460 | 14.225 |
| Full | 147 | 169 | 159 | 25 | 16 | 19.24 | .787758 | 14.215 |

All 177 drawings were valid and solved in every arm. The peak shift is the largest L1 displacement of a vertex per design, measured from the original predicted closure to the solved result. Every solve respected its own 10 mm local budget. Centroid alignment removes panel translations for IoU and Chamfer. The tables use the same panel pairs throughout.

## Where the additional passes came from

Late gained 18 combined passes over Baseline. Amount gained 24 over Late and Gather a further 33, with no losses on this endpoint. Adding ease before closure fixed two violations and introduced one, leaving all combined passes unchanged. Full versus Late corrected 293 seam violations and introduced two. Of 57 new combined passes, 52 had an isolated obstruction even with free chord rotation under the original radius, one had a direction or curve obstruction and one failed only with shared vertices. Three had feasible length systems. All 57 ended outside the original 10 mm envelope. In total 75 Full solutions exceeded this envelope. This measures the effect of changing the construction. It cannot establish an advantage at equal total displacement.

The mean change in IoU from Late to Full was +.000337 (paired 95% interval −.002107 to +.003088). Chamfer changed by −.070 mm (−.295 to +.158). Of the 57 gains, IoU decreased on 32 and increased on 25. The small average does not imply individual shape preservation. Of 59 designs missing a complete geometric match under Free, 13 passed both fixed checks under Late and 45 under Full. Only one of four new exact image graphs passed under Full. Of 125 designs whose encoded targets passed direct checks, 116 passed under Full, compared with 43 of the other 52.

The starting drawing limited repair even with correct instructions. A second question is how often the ordinary correspondence procedure recognizes these successes. The [rematching protocol](timing-rematch.md) keeps that question separate from learning the declarations.

## Reproduction

Run [closure_timing.py](../experiments/structure/closure_timing.py) with the frozen feature, data, serial, plain, relation, fit, prior, training, study, paired and reference paths. Then run [closure_motion.py](../experiments/structure/closure_motion.py) with the last three paths. Each program processes the first eight ranks before all 500. Use `--published` to check the archived cases and public tables. The private directory for the second script is `timing_motion`.

| Stage | Commit | Full receipt |
|---|---|---|
| Timing | f984f17b | 564448a33ddd1559bd785abc364a988fac40732fd533a6b8433217234ec77b30 |
| Motion | 817f20bc | fe79fc610c964f59012aaad67f4fce4a53abca15ec29cf60fa2fb2a14383d36d |
