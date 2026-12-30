# Lower normalization costs did not improve the generated sewing order

[S385 protocol](edge-partition.md) · [S386 protocol](edge-partition-gap.md) · [Outcomes](../reports/edge_partition_scores.csv) · [Paired changes](../reports/edge_partition_pairs.csv) · [Decision](../reports/edge_partition_gate.csv)

Both planners saw the same single images and 301,662 training stitches. We changed the training loss, keeping the original Joint vocabulary, initialization, features, order, 18 epochs, image-only decoder and typed instruction readout. The new loss redistributes scores between each declared panel edge and all options consuming it. It reduces a bound on the sum over legal layouts while preserving every legal layout score for fixed logits.

## Autonomous generation

| Population | Planner | Panel count | Graph | Signed order | Contour | Correct types and donors | Full program |
|---|---|---:|---:|---:|---:|---:|---:|
| All 500 | Joint |419|347|336|211|209|117|
| | Balanced |420|340|324|201|209|116|
| Unfamiliar contours 111 | Joint |68|41|35|13|6|4|
| | Balanced |69|38|33|8|5|2|
| Unfamiliar graphs 42 | Joint |24|8|7|4|0|0|
| | Balanced |24|7|6|3|1|0|
| New external adjacencies 14 | Joint |6|3|2|1|0|0|
| | Balanced |7|3|3|1|1|0|

The groups are nested. All 500 attempts per method yielded a legal discrete plan. A full program needs the signed order and a single correspondence supporting all requested types, directions and values within 3 mm. These measures precede drawing, geometric verification and assembly. Joint here names the baseline planner.

Balanced gained one graph and lost two on 42, a difference of −2.38 points (95% contour bootstrap interval −9.52 to +4.76). On all 500 it gained 10 graphs and lost 17. It gained nine signed orders and lost 21, a difference of −2.40 points (−4.68 to −0.34). Keep Joint. The registered criteria do not support advancing Balanced to coordinate generation.

On frozen predictions, two steps [reduced the sum of absolute differences](../reports/edge_partition_bound.csv) between expected declared and consumed edge counts on every input for each model. The means changed from 6.659 to 5.663 under Joint and from 7.302 to 6.045 under Balanced. The associated log partition bounds fell by 0.493 and 0.656 nats on average. Both effects compare a model with itself. The trained models differ, and the tighter loss did not lead to fewer discrepancies between the new model's raw marginals.

## Reference-assisted diagnostic

[Paired margins and forced recoveries](../reports/edge_partition_gap.csv) report counts and means in millionths of a nat. We supplied the correct panel names and all pair multiplicities on the 42 unfamiliar graphs. Each solve could still select edge indices, sewing order and commands. The selected layout may differ from the target. Joint reproduced the archived S358 restricted optimum scores. All 42 pairs completed.

| Planner | Signed order before → after | Correct types and donors after | Full programs after | Positive deficit | Larger than further bound reduction |
|---|---:|---:|---:|---:|---:|
| Joint |7 → 25|3|0|35|32 of 35|
| Balanced |6 → 26|5|0|36|34 of 36|

The unrestricted winner scored above the best plan with the correct named graph by 38.88 nats on average for Joint and 39.40 for Balanced. Anonymous graph success permits panel renaming, so a correct anonymous graph may still incur a deficit. Moving from two to 32 updates lowered the upper bound by 5.01 and 5.16 nats respectively. All legal scores stayed fixed. The deficits exceeded the additional reduction in most cases, including all 12 positive deficits per model among the 14 new external adjacencies. These are comparisons within a frozen model. Neither score calibration across models nor the effect of retraining follows from them.

Stop increasing the iteration count. Test competition between legal layouts during training. Even with connectivity supplied, most designs still need a better choice of order or instruction. All findings are exploratory on reused development images. No reserved test result enters this study.

## Reproduction

Use the frozen private archives from [S314](boundary-energy-results.md), [S356](both-endpoints-results.md) and [S358](supplied-connectivity.md). Set PYTHONPATH to include the repository root and scripts. Use a single CPU thread. The eight positional paths identify the feature store, training data, serial and plain runs, paired archive, private study root, feature tower and local feature cells. REFS is the validation reference file. Use a fresh directory for new outputs, retaining the checked upstream archives under ROOT.

```bash
python -B -m experiments.structure.train_edge_partition "$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS" --first
python -B -m experiments.structure.train_edge_partition "$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS"
digest() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
args=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS" "$(digest edge_partition_fit)")
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.predict_edge_partition "${args[@]}" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_edge_partition "$ROOT" "$PAIRED" "$REFS" "$DATA" "$(digest edge_partition_plans)" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.edge_partition_gap "${args[@]}" "$PAIRED" "$REFS" "$(digest grade_edge_partition)" $phase
done
```

To verify sealed results instead, run the last three modules with both --full and --published. S386 recomputes eight unfamiliar cases before completing the full population. Training and raw model outputs remain private. Source files cover [the bound](../experiments/structure/edge_partition.py), [training](../experiments/structure/train_edge_partition.py), [blind prediction](../experiments/structure/predict_edge_partition.py), [assessment](../experiments/structure/grade_edge_partition.py) and [target-restricted decoding](../experiments/structure/edge_partition_gap.py).

| Completion record | SHA-256 |
|---|---|
| Training | `9ce92256090deba03d2e2fed7fd139071b2c31bf90eb6795be6ac1c376e38e33` |
| Plans | `73862316a2739a08c434c9afe91668661947b380afc6b068be3f7fcd29d53ec7` |
| Grades | `3b5437078310e87093db659d53193677551cadcf47b407e12876336e1a45e159` |
| Diagnostic | `efe10964e4f7301c49b06977dfb19ec4a7c53062e38889b4dbcfeb2cada28ba9` |
