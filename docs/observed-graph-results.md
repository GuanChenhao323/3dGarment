# Does ranking complete training graphs change coverage?

[Training protocol](observed-graph-loss.md) · [Independent grades](../reports/observed_graph_scores.csv) · [Paired changes](../reports/observed_graph_pairs.csv) · [Decision](../reports/observed_graph_gate.csv) · [Rival protocol](observed-graph-rivals.md) · [Rival counts](../reports/observed_graph_rivals.csv)

## S387. Competition during training

Joint and Observed used the same 10,000 images, initialization, supervision, minibatches and 18 epochs. Observed added a classification loss over 2,357 distinct named panel multigraphs. For each graph we averaged the exponentiated structural scores of its unique layouts. There were 4,392 layouts in all and up to 38 per graph. Names matter here. The anonymous graph inventory is smaller because it merges isomorphic graphs. Neither model received any target panels or links at inference. Both used the same integer decoder over local choices, which can assemble a graph absent from the training bank. No plans were rejected.

| Population | Planner | Panel count | Graph | Signed order | Contour | Correct types and donors | Full program |
|---|---|---:|---:|---:|---:|---:|---:|
| All 500 | Joint |419|347|336|211|209|117|
| | Observed |411|341|326|196|211|123|
| Unfamiliar contours 111 | Joint |68|41|35|13|6|4|
| | Observed |69|40|34|7|10|4|
| Unfamiliar graphs 42 | Joint |24|8|7|4|0|0|
| | Observed |25|9|7|3|1|0|
| New external adjacencies 14 | Joint |6|3|2|1|0|0|
| | Observed |6|2|1|0|0|0|

The four sets are nested. Full program checks signed order, types, donors and amounts within tolerance under one correspondence. It ignores free edges. It precedes projection and cannot establish geometric verification. Joint names the original planner in these tables.

On the 42, Observed gained three correct graphs and lost two (difference +2.38 percentage points, 95% contour bootstrap interval −7.14 to +11.90). It gained and lost two signed orders. On all 500 it gained 17 and lost 27 signed orders (−2.00 points, −4.70 to +0.60) but gained 11 and lost five full programs (+1.20 points, −0.38 to +2.76). The net program gain came entirely from designs with familiar contours. These differences do not meet the preregistered criteria for drawing. Keep Joint.

## S388. Can a training layout already beat the target?

After grading, we supplied the true panel names and pair multiplicities for the same 42. No target named graph occurred in the training bank. The restricted solve found the best layout with those counts. The solver still chose boundary subdivisions, sewing order and instructions. Joint recovered 25 signed orders, Observed 24. Each recovered three complete type and donor assignments and zero full programs. All solves completed.

For every anonymous graph error we looked up the emitted layout and independently scored every layout in the training bank. We used the strongest single rival here. Training pooled layouts within each graph. The two comparisons answer different questions.

| Error subset | Errors | Exact layout seen | Only named graph seen | Neither seen | A seen rival beats the best target graph layout | Only new rivals beat it |
|---|---:|---:|---:|---:|---:|---:|
| Joint, unfamiliar graphs |34|6|10|18|25|9|
| Observed, unfamiliar graphs |33|5|9|19|29|4|
| Joint, new external adjacencies |11|2|2|7|7|4|
| Observed, new external adjacencies |12|1|3|8|10|2|

No score ties within 0.0001 nats. The emitted winner may be new even when another, familiar layout also outranks the best target graph layout. In neither arm did only new layouts cause the decisive deficit on a third of the errors. Before adding online rival search, test how much image-specific evidence changes the preference between a documented structure and an existing competitor. A fixed score ordering cannot establish whether removing a training example or changing the loss would fix it. Development diagnostics only.

## Reproduction

Start from the same private inputs and the sealed training and diagnostic archives from [S314](boundary-energy-results.md), [S356](both-endpoints-results.md) and [S358](supplied-connectivity.md). Set PYTHONPATH to include the repository root and scripts. Use a single CPU thread. The eight positional paths identify the feature store, training data, serial and plain runs, paired archive, private study root, feature tower and local feature cells. REFS is the validation reference file. Use a fresh directory for new outputs, retaining the checked upstream archives under ROOT.

```bash
python -B -m experiments.structure.train_observed_graph "$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS" --first
python -B -m experiments.structure.train_observed_graph "$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS"
digest() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
args=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS" "$(digest observed_graph_fit)")
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.predict_observed_graph "${args[@]}" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_observed_graph "$ROOT" "$PAIRED" "$REFS" "$DATA" "$(digest observed_graph_plans)" $phase
done
for phase in "" "--full"; do
  python -B -m experiments.structure.observed_graph_rivals "${args[@]}" "$PAIRED" "$REFS" "$(digest grade_observed_graph)" $phase
done
```

To verify sealed results instead, run the last three modules with both --full and --published. S388 recomputes eight unfamiliar cases before completing the full population. Training and raw model outputs remain private. Source files cover [graph loss](../experiments/structure/observed_graph_loss.py), [training](../experiments/structure/train_observed_graph.py), [blind prediction](../experiments/structure/predict_observed_graph.py), [assessment](../experiments/structure/grade_observed_graph.py) and [the strongest observed rival](../experiments/structure/observed_graph_rivals.py).

| Completion record | SHA-256 |
|---|---|
| Training | `1107b9f6b53b882c277d5bf195d21210834b8fc31d04338a2b62f6d7277000c5` |
| Plans | `8fc01994cc61dfdafb3c3bff0f8098ff2ecb8b75fc581a2d82d05e78f0a46774` |
| Grades | `ab366b2cdb201d3b28108727d4f78f364329e609768fc15f3a507fcfe0938fda` |
| Rival analysis | `9a734e4e2e7e08245ad06c0d1fe9054729c5b881d626d30443e0690d5c12ae2e` |
