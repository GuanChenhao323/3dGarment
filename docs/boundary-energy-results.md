# S314. Boundary supervision changed common contours

[Registered comparison](boundary-energy.md) · [Counts](../reports/boundary_energy_scores.csv) · [Paired changes](../reports/boundary_energy_pairs.csv) · [Decision](../reports/boundary_energy_gate.csv)

Two image models learned from 10,000 training designs and 301,662 stitch declarations. Each panel mask implies three counts, indicating presence, sewn edges and free edges. Summing over options at the same slot with the same triple left 697 categories for the auxiliary loss. Both models kept the original classification and command objectives. Marginal added separate ranked scores for these variables. Joint used Euclidean distances to score their distribution together. Their distances differ in scale when several counts differ. They share initialization, image features, batch orders, parameters and the exact-cover decoder with Height.

| Model | Graph /500 | Signed /500 | Exact /500 | Named program /500 | Exact /111 | Graph /42 | Signed /42 | Exact /42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height |331|323|195|77|9|8|6|4|
| Slot |340|330|203|79|8|7|7|3|
| Marginal |334|325|207|77|8|7|6|4|
| Joint |347|336|211|77|13|8|7|4|

The primary endpoint gave one gain and one loss for Joint relative to Marginal on 42 unfamiliar graphs, a zero net effect with a paired 95% contour-cluster interval of −7.14 to +7.14 percentage points. Both methods had four exact contours without rejecting any inputs. None of these four methods recovered a complete named program on the 42.

On 500 images Joint gained 18 exact contours and lost 14 against Marginal (+0.80 points, −1.17 to +2.85). Against Height the changes were 30 gains and 14 losses (+3.20 points, +0.45 to +6.03). This is a secondary comparison. The same pair gained six complete named programs and lost six. Exact contours check discrete sewing topology and free-edge order. Named program recovery checks the original addresses with independent commands. Neither measures final coordinates.

## Does the change remove the fixed-boundary obstruction?

In [S313](boundary-capacity-results.md) 23 selected designs received no proposed stitch total equal to the reference. Neither new predictor recovered any of those 23 totals. Of the 14 where arbitrary rewiring could not recover the graph on any pooled proposal, each new model produced the right number of panels on three and enough edges per panel on zero. On all 42 the capacity counts for Height, Slot, Marginal and Joint were 18, 18, 19 and 18 respectively. No drawing or preference threshold fired. Test [joint selection with different addresses](ordinal-cover.md).

## Reproduction

Use the [S303 environment](degree-count-results.md#reproduction) and existing S313 archives. The first two commands are for fresh fits. Only the final invocation of each subsequent stage requires the published tables. A trusted completed archive can skip directly to each full published check. Replaying prediction solves all covers again.

```bash
inputs=("$ft" "$data" "$serial" "$plain")
images=("$star" "$v/features" "$v/../features")
train=(experiments.structure.train_boundary_energy "${inputs[@]}" "$paired" "${images[@]}")
"${cpu[@]}" -m "${train[@]}" --first
"${cpu[@]}" -m "${train[@]}"
predict=(experiments.structure.predict_boundary_energy "${inputs[@]}" "${images[@]}" "$(sha256sum "$star/boundary_energy_fit/all/done.json" |cut -d' ' -f1)")
for stage in predict grade; do
  if [[ $stage == predict ]]; then
    cmd=("${predict[@]}")
  else
    cmd=(experiments.structure.grade_boundary_energy "$star" "$paired" "$refs" "$(sha256sum "$star/boundary_energy_plans/all/done.json" |cut -d' ' -f1)")
  fi
  "${cpu[@]}" -m "${cmd[@]}"
  "${cpu[@]}" -m "${cmd[@]}" --published
  "${cpu[@]}" -m "${cmd[@]}" --full
  "${cpu[@]}" -m "${cmd[@]}" --full --published
done
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_*boundary_energy*.py
```

Implementation at 881073bd and 59a72534. Full private fit, prediction and grade receipts start with `e2621e6ccc68`, `5d878c101f8c` and `7168ea81ebfc`.
