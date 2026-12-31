# S441. Copying a supplied ratio matched the learned transform

[Protocol](gather-star-links.md) · [Blind scores](../reports/gather_star_scores.csv) · [Paired changes](../reports/gather_star_pairs.csv) · [Graph sizes](../reports/gather_star_sizes.csv) · [Supplied ratios](../reports/gather_star_assisted.csv) · [Decision](../reports/gather_star_gate.csv)

## Training and prediction

Across 10,000 training designs, 52,278 variable gather stitches formed 43,864 directed panel pairs. All 4,478 pairs with multiple variable gathers agreed within the pair. We regressed log ratios between different ordered pairs. Of 3,440 directed links with at least twelve joint examples, 397 survived the leave-one-design-out screen. A cyclic shift of the source values retained 17 links. Of the 397 selected links, 272 had slope within 0.00001 of one and intercept within 0.00001 of zero. These training associations do not prove that two quantities come from the same program variable.

At inference the graph uses predicted panel identities and directed stitches. Each root controls its child pairs directly. Across 500 drawings, 2,408 variable stitches formed 2,025 directed pairs. We assigned them to 1,161 roots including singletons. The 864 links included 654 between disjoint panel pairs. A nonidentity transform was used on 271 links. At least one link was used on 210 drawings. The shifted arm used only 19 links.

Learned transfer changed 203 command lists, copying the root changed 202 and the shifted control changed 17. All of them passed on the same designs as the unmodified medians. They recovered 120 complete signed programs, 78 exact boundary programs and 97 full command sets under the fixed geometric map. There were no gains or losses on any of the three tests. Full command recovery remained four on the 111 unfamiliar contours and zero on the 42 unfamiliar multigraphs. The drawing criterion failed.

## Supplying the root ratio

Of 152 designs with a complete geometric map and correct types and donors, only 14 received any link. All 14 had at least one numerical error. On the 152 designs, 150 variable panel pairs became 120 groups. We substituted the reference ratio at each of the 28 nonsingleton roots. No root was ambiguous. Each method saw the same supplied values. The 58 child stitches did not receive their own target. Singletons kept their predicted ratios.

| At the same supplied roots | Child seams fixed | Child seams harmed | All commands on 152 | On the ten new complete cases |
|---|---:|---:|---:|---:|
| Keep child values | 0 | 0 | 97 | 1 |
| Copy ratio | 53 | 0 | 109 | 3 |
| Apply proportional change | 43 | 2 | 105 | 2 |
| Apply learned transform | 53 | 0 | 109 | 3 |

The blind geometric count is 97 of 500. The supplied-root result is conditional on correct geometric correspondence and direction. Its extra twelve passes use information unavailable at inference. These are checks of commands on a fixed map. There was no projection, simulation or intervention on the source pattern.

Allowing a reference to choose every root, including singletons, permits 139 complete command sets under copying and under learned transforms, matching independent pairs. This diagnostic inverts each acceptable interval through the clipped transform, including constant regions at the two limits. Actual child transfer tied copying, so the editing criterion failed. We [hold supplied values fixed and reassign child pairs](gather-link-specificity.md) to determine whether link choice itself matters.

## Reproduction

Use [S440](gather-relative-shift-results.md#reproduction) with the same private archives. The runner applies the pilot, its replay, the complete split and its replay to each stage.

```bash
run_stage experiments.structure.fit_gather_stars "$ROOT" "$PAIRED" "$DATA"
run_stage experiments.structure.gather_star_choice "$ROOT"
run_stage experiments.structure.grade_gather_stars "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_fit_gather_stars.py tests/test_gather_stars.py tests/test_gather_star_tables.py
```

| Stage | Revision | Full receipt SHA-256 |
|---|---|---|
| Fit | 5c706f3e | `db615f815664bde4815dae252bf846caa467453236b1f383443e65ad462dab1e` |
| Generation | f3243aee | `6f1f37e66994789c1f7f3e562e12b860f8d0c48616367347227421914adc5511` |
| Evaluation | b864423b | `a3a56ee25dc75215eefb54b2c869de664a4049835ea35717698acaf3ca3af52b` |
