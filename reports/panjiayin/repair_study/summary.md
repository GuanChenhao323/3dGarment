# Synthetic repair study

Synthetic garments only (200 garments, families ['bodice', 'bodice_ease', 'skirt', 'mirror']). Not GarmentCodeData; no simulation; no physical sewing. Repeats are different injected defects, not independent garments.

Errors/skips: 0 errors, 200 skipped.

## Repair arm

Medians over runs (per method). `hard_ok` = every hard residual < 0.1 mm, recomputed independently. `inj_recovery` = 1 - remaining/injected error at the injected points.

| method | n | accepted | hard_ok | T2 pass | move max (mm) | shape err max (mm) | inj_recovery | untouched moved frac | max move on untouched | runtime (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 2100 | 0.000 | 0.005 | 0.364 | 0.000 | 5.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| B1 | 2100 | 0.790 | 1.000 | 1.000 | 2.500 | 2.500 | 0.493 | 0.483 | 0.675 | 6.61 |
| B2 | 2100 | 0.935 | 1.000 | 1.000 | 1.693 | 3.663 | 0.269 | 0.690 | 0.412 | 13.59 |
| GN_global | 2100 | 0.935 | 1.000 | 1.000 | 1.693 | 3.665 | 0.269 | 0.690 | 0.404 | 5.10 |
| GN_local | 2100 | 0.935 | 1.000 | 1.000 | 1.885 | 3.564 | 0.290 | 0.364 | 0.400 | 5.62 |

### GN_local vs GN_global, paired by run (local minus global)

| metric | median diff | local better | tie | global better |
|---|---|---|---|---|
| untouched_moved_frac | -0.1905 | 1366 | 595 | 2 |
| shape_err_mean_mm | -0.0146 | 1468 | 494 | 1 |
| move_max_mm | +0.0292 | 87 | 537 | 1339 |
| inj_recovery | +0.0039 | 1268 | 538 | 157 |

Pairs where both accepted: 1963.

### GN_local by family and magnitude

| family | magnitude | n | accepted | inj_recovery median [IQR] | shape err max (median) |
|---|---|---|---|---|---|
| bodice | 2 | 200 | 1.000 | 0.277 [0.248, 0.353] | 1.445 |
| bodice | 5 | 200 | 1.000 | 0.279 [0.256, 0.361] | 3.606 |
| bodice | 10 | 200 | 0.960 | 0.277 [0.258, 0.369] | 7.226 |
| bodice_ease | 2 | 200 | 1.000 | 0.096 [0.034, 0.250] | 1.807 |
| bodice_ease | 5 | 200 | 1.000 | 0.226 [0.114, 0.250] | 3.868 |
| bodice_ease | 10 | 200 | 1.000 | 0.250 [0.181, 0.268] | 7.500 |
| skirt | 2 | 100 | 1.000 | 0.500 [0.500, 0.500] | 1.000 |
| skirt | 5 | 100 | 1.000 | 0.500 [0.500, 0.500] | 2.500 |
| skirt | 10 | 100 | 0.550 | 0.500 [0.500, 0.500] | 5.000 |
| mirror | 2 | 200 | 1.000 | 0.348 [0.297, 0.442] | 1.305 |
| mirror | 5 | 200 | 1.000 | 0.342 [0.295, 0.415] | 3.290 |
| mirror | 10 | 200 | 0.580 | 0.349 [0.293, 0.439] | 6.511 |

Rejections by method and reason: `{"B1": {"moved_too_much": 441}, "B2": {"moved_too_much": 137}, "GN_global": {"moved_too_much": 137}, "GN_local": {"moved_too_much": 137}}`

## Wrong-declaration arm (GN_local)

Outcome = first layer that stops the corrupted declaration.

| corruption | n | solver_unsolvable | solver_move_budget | solver_degenerate | solver_stalled | solver_max_iter | solver_diverged | sewcheck_T0 | sewcheck_T2 | accepted_undetected |
|---|---|---|---|---|---|---|---|---|---|---|
| gather_for_plain | 300 | 0 | 277 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| intent_swap | 400 | 51 | 49 | 0 | 0 | 0 | 0 | 0 | 0 | 300 |
| drop_relation | 400 | 0 | 0 | 0 | 0 | 0 | 0 | 400 | 0 | 0 |
| contradiction | 300 | 300 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### By corruption detail

| corruption | detail | family | n | outcome counts |
|---|---|---|---|---|
| contradiction | gather r=1.5 added on a seam_equal pair | bodice | 100 | `{"solver_unsolvable": 100}` |
| contradiction | gather r=1.5 added on a seam_equal pair | bodice_ease | 100 | `{"solver_unsolvable": 100}` |
| contradiction | gather r=1.5 added on a seam_equal pair | mirror | 100 | `{"solver_unsolvable": 100}` |
| drop_relation | seam relation removed | bodice | 100 | `{"sewcheck_T0": 100}` |
| drop_relation | seam relation removed | bodice_ease | 100 | `{"sewcheck_T0": 100}` |
| drop_relation | seam relation removed | mirror | 100 | `{"sewcheck_T0": 100}` |
| drop_relation | seam relation removed | skirt | 100 | `{"sewcheck_T0": 100}` |
| gather_for_plain | seam_equal -> gather r=1.2 | bodice | 100 | `{"solver_move_budget": 96, "accepted_undetected": 4}` |
| gather_for_plain | seam_equal -> gather r=1.2 | bodice_ease | 100 | `{"accepted_undetected": 14, "solver_move_budget": 86}` |
| gather_for_plain | seam_equal -> gather r=1.2 | mirror | 100 | `{"solver_move_budget": 95, "accepted_undetected": 5}` |
| intent_swap | ease -> seam_equal | bodice_ease | 37 | `{"accepted_undetected": 37}` |
| intent_swap | gather -> seam_equal | skirt | 100 | `{"solver_unsolvable": 51, "solver_move_budget": 49}` |
| intent_swap | seam_equal -> ease r_max=0.03 | bodice | 100 | `{"accepted_undetected": 100}` |
| intent_swap | seam_equal -> ease r_max=0.03 | bodice_ease | 63 | `{"accepted_undetected": 63}` |
| intent_swap | seam_equal -> ease r_max=0.03 | mirror | 100 | `{"accepted_undetected": 100}` |

`solver_move_budget` means the corruption was stopped by the displacement budget, not recognised as a wrong declaration.
