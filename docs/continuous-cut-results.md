# S282. Releasing the unsewn edges repairs one autonomous design

[Protocol](continuous-cut.md) · [Final scores](../reports/continuous_cut_scores.csv) · [Paired changes](../reports/continuous_cut_changes.csv) · [Solver outcomes](../reports/continuous_cut_search.csv)

After [S281](cut-reflection-results.md) we kept the same program and solved drawing but moved vertices and Bézier controls continuously. A well-defined cutting angle uses the two curve tangents. We opened acute angles and estimated separating directions at detected crossings. Each edit required a fresh cut check and the original motion certificate. This method cannot repair a bad sewing instruction.

| Input | Protected lengths | Changed panels | Designs touched | Failed cuts / 42 | T2 | Joint | Unsewn length change, total mm |
|---|---|---:|---:|---:|---:|---:|---:|
| Autonomous | Original | 0 | 0 | 25 | 0 | 0 | 0 |
| Autonomous | All | 4 | 4 | 25 | 0 | 0 | 0 |
| Autonomous | Sewn | 10 | 7 | 24 | 0 | 0 | 18.197 |
| Supplied | Original | 0 | 0 | 25 | 7 | 3 | 0 |
| Supplied | All | 5 | 5 | 22 | 7 | 3 | 0 |
| Supplied | Sewn | 8 | 7 | 22 | 7 | 3 | 9.868 |

Sewn kept the all-edge successes and allowed changes to unstitched lengths only on failed panels. Six unstitched edges changed by more than 0.000001 mm under autonomous generation, with maximum 3.848 mm. Three changed under supplied plans, with maximum 3.825 mm. No sewn length changed above tolerance. No design lost a T2 or joint pass. One fewer autonomous failure falls below the required three, so neither S282 variant qualifies for expansion.

Of 54 autonomous failing panels, 17 had no continuous degrees of freedom in this formulation. In these panels every vertex touched an arc and there were no Bézier controls. We [test arc motion separately](arc-cut.md). Other outcomes include optimization failures and panels still failing T1 after adding constraints. The algorithm is conservative and a failed search does not imply no valid shape exists.

## Replay

Use the [S281 setting](cut-reflection-results.md#replay) with the frozen Coupled solutions and their initial drawings. The [optimization](../experiments/structure/continuous_cut.py) and [evaluation](../experiments/structure/grade_continuous_cut.py) are both present at `6f79dfc5`. The solver uses SciPy SLSQP with the analytic edge-length Jacobian. For an arc, freeze the endpoints and radius. Where the solved arc itself differs from the raw input the conservative control bound declines a change to that panel. Failed panels with unsupported defects keep their original geometry. A successful nonlinear optimization still requires a fresh T1 check and all numerical certificates. Solver termination without an accepted candidate does not certify impossibility.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_continuous_cut.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_continuous_cut "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_continuous_cut "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_continuous_cut "$star" "$paired" "$refs" --full
sha256sum "$star/continuous_cut"/{first,all}/done.json
```

Report counts include the 42 unfamiliar graphs. The first eight ranks replay one unfamiliar design and seven familiar smoke tests. A `passN` status means the panel was accepted in round N. Sewn records a retained Fixed pass or an identical set of protected lengths separately. The `sewn_nm` field reports maximum observed difference to the nearest nanometre. For measured spatial quantities divide micrometres by 1,000 to recover mm. The IoU and stitch F1 columns sum parts per million over designs.

Pilot receipt `e55709f19e8ddcb018a917bdb3ffe4a0ae76c0abef1b132fa268085bab99661e`. Full receipt `ca7f64c7615eb6d864fd8746e7cc777684f22b6249a1e7eb1f51fe8610f9e9b1`.
