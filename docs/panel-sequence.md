# Predicting panel boundaries with a literal edge path

The [reference coverage audit](image-amount.md#can-panel-sequences-be-reused-without-restricting-the-set-of-outlines) found that 61 of 62 new oriented orders could be spelled with existing single-panel words. Here each model must select the panels and edge classes directly from a projected image before the [global assignment](joint-assignment.md) predicts partners and opening attributes. The only training vocabulary consists of sequences of free edges, openings and closures. There is no lookup of a reference design, coordinate, panel name, relation or partner during inference.

## Matched generation

We keep the same 10,000 training designs, frozen visual inputs, initialization seed 1212, optimizer, update order and 18 epochs for both decoders. The smoke run has 128 designs, two epochs and eight validation cases. We train a 96-unit LSTM with an image embedding, previous token and indices of the panel, edge and number of live openings. Each full decoder has 487,227 parameters. We hold the 947-dimensional output and input vocabulary fixed across arms. Some input embeddings have no use in the edge arm. Effective capacity, number of predicted symbols and computation differ.

The edge decoder spells out every edge and emits a delimiter after every panel. The mixed decoder chooses among 937 training words or spells out individual edges. During training each panel independently takes the literal path with probability 0.2 each epoch. Of 1,969,920 panel occurrences, 394,265 used this path. Both decoders use a separate final stop. Across all epochs the edge arm received 15,367,464 prediction targets and the mixed arm 4,798,529. Our older class predictor terminated on the last delimiter and had a narrower vocabulary, so it serves as historical context only.

We compute log probabilities before applying legality masks. For a word to be legal, every prefix must leave between zero and 128 live seams. Every completed panel contains at least three edges. A final stop requires at least one closed seam, no live seams and a panel boundary. We retain the original bound of 320 expanded actions, counting the last delimiter as the original end. A rejected search contributes zero to accuracy. The edge arm cannot choose whole words at inference. New edges remain possible in the mixed arm.

The primary search keeps eight paths by cumulative log probability. When paths expand to the same positions we keep the highest-scoring encoding at the end. We select by mean log probability per **expanded** action, then use joint assignment. The paired comparison is exploratory on the development split. Greedy, separate assignment and any-of-eight are secondary. For any-of-eight, each metric can select a different candidate. Only a single selected candidate could be used as an autonomous prediction.

## Initial results

The [structure table](../reports/panel_sequence_500.csv), [paired contrasts](../reports/panel_sequence_paired_500.csv) and [encoding counts](../reports/panel_sequence_paths_500.csv) retain all inputs. Exact requires the full cyclic sewing graph, including free-edge positions. Oriented ignores free edges while retaining sewing order and flips. The 111 unseen graphs include 62 previously unseen oriented orders. Neither set demonstrates coverage beyond the drafting library.

| Decoder | Valid | Exact | Oriented | Exact unseen / 111 | New order / 62 | Any exact / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Edge | 486 | 157 | 251 | 1 | 0 | 226 |
| Mixed | 489 | 160 | 255 | 1 | 0 | 207 |
| Prior class predictor | 493 | 165 | 263 | 0 | 0 | 246 |
| Prior full actions without reassignment | 485 | 183 | 267 | 2 | 1 | 269 |

Mixed gained 23 exact graphs and lost 20 relative to edge, a net 0.6 percentage points (95% paired bootstrap interval −2.0 to 3.2). The oriented difference was 0.8 points (−1.8 to 3.4). The two exact unseen successes occurred on different designs. No mixed candidate recovered a new oriented order, compared with two designs for edge. Among the 489 mixed selections, 201 used at least one literal panel. Of these, 55 contained a panel word absent from training. None of those 55 achieved an exact graph. Novel words may be errors. These counts do not establish that a new style was reproduced.

## Does a unique spelling recover candidate diversity?

Of 3,885 completed mixed paths, 1,898 repeated another path's expanded sequence, leaving 1,987 distinct candidate sequences summed across designs. The edge run produced 3,849 distinct candidates. We froze the mixed network and assignment weights and added two post hoc search controls. Unique maintains a prefix tree over the training vocabulary and forbids the literal panel delimiter at any complete training word. It allows subsequent edges and thus preserves every class sequence through a unique encoding. Closed disallows every literal edge, restricting output to the vocabulary. Neither control changes the learned probabilities. Beam pruning occurs before a literal prefix necessarily reaches a delimiter, so removing redundant completions cannot guarantee a full beam.

The [control results](../reports/panel_unique_500.csv), [paired comparisons](../reports/panel_unique_paired_500.csv) and [path counts](../reports/panel_unique_paths_500.csv) show that removing repeats was insufficient.

| Search | Distinct candidates | Any exact | Selected exact | Selected oriented | Any exact unseen | Selected exact unseen |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 1,987 | 207 | 160 | 255 | 3 | 1 |
| Unique | 3,976 | 207 | 160 | 251 | 0 | 0 |
| Closed | 3,905 | 278 | 165 | 271 | 7 | 1 |

Unique gained 11 designs with an exact candidate and lost 11 compared with mixed. It recovered a valid selection on all 500 images. In 493 candidate lists at least one path contained a training-unseen panel word. No such path gave an exact graph. Closed recovered an exact candidate for 73 additional designs and lost two. Its selected graph gained seven and lost two relative to mixed. The net change was one percentage point (95% interval −0.2 to 2.2). Closed cannot express a new panel word in this encoding. None of the three primary selections recovered a new oriented order.

## Where is the exact graph lost?

The [coverage audit](../reports/panel_sequence_coverage_500.csv) partitions all 500 designs by the first failed necessary condition across the completed beam. The degree test requires the correct multiset of sewn endpoint counts per panel. The ring test additionally requires the multiset of cyclic occupancy words on the boundaries to agree. Assignment gap means that at least one candidate passed the ring test and none recovered the exact graph after assignment. This is an upper bound on what rewiring could rescue. A ring match may still have the wrong opening and closure partition. Selection gap means the beam contained an exact graph but the single choice was wrong.

| Search | No path | Degree miss | Ring miss | Assignment gap | Selection gap | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Edge | 14 | 166 | 83 | 11 | 69 | 157 |
| Mixed | 11 | 198 | 72 | 12 | 47 | 160 |
| Unique | 0 | 215 | 70 | 8 | 47 | 160 |
| Closed | 4 | 135 | 72 | 11 | 113 | 165 |

We also locate the candidate with exactly the reference class sequence in source order and test assignment on that specific path. For mixed, 194 designs contained this sequence and 187 of those paths yielded an exact graph. For closed, the figures were 273 and 262. The invariant graph can also match after changing the serialized sequence. This explains why the full exact candidate count can exceed the number of matching class sequences.

Among 62 new orders the mixed arm rejected five, missed the degree multiset on 54, missed cyclic occupancy on one and had two remaining assignment gaps. No candidate contained the reference class sequence. Closed recovered that sequence on three designs and assigned two exactly. Both exact graphs were lost at selection. Even perfect selection over the closed beam would recover only two new oriented orders. For the 111 unseen graphs the closed beam has seven exact candidates. Of 113 lost selections across the full set, 107 concern seen graphs. A better ranker alone is unlikely to address unfamiliar structures.

## Decision

Keep the prior generator and solver. Neither shorter sequences nor additional distinct candidates established a generalization gain. These structural probes do not assess generated coordinates, executable relations, T2 or physical validity. The closed vocabulary is a diagnosis and will not replace the free-form path.

[SewFusion](https://arxiv.org/html/2609.23548v1) includes panel identity, ordered edge types and stitch tags in its discrete representation. [PatternGSL](https://arxiv.org/html/2606.24564v1) sorts names when constructing stable panel identifiers. We checked the first 128 designs of each development split. The training sample contained 1,468 panel instances and 70 distinct names. All 128 lists were sorted, as were the 128 validation lists. We propose testing whether predicting part identity during training helps the image encoder infer which panels are present and their sewn degrees. Hold out ground-truth names at inference, include a matched supervision control and isolate unseen structures. No design in this study establishes coverage beyond the original library.

## Reproduction

Use the paths from [global assignment](joint-assignment.md#reproduction), with J for the original trained assignment models, J/full/structure for the previous complete scores and D/order for the sealed position probe. Use a new W under the server home. We ran training on one available A800, and search and scoring on CPU with one thread per process. The previous control scores in the smoke table use full models and only check the grading interface. They do not compare smoke model quality.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
base=("${args[@]:0:4}")
for s in small full; do
  flags=()
  passes=(--first "")
  if test "$s" = small; then flags=(--small); passes=(--first); fi
  "${py[@]}" scripts/train_panel_sequence.py "${base[@]}" "$W/$s/fit" --cuda "${flags[@]}"
  for flag in "${passes[@]}"; do
    "${py[@]}" scripts/predict_panel_sequence.py "${base[@]}" "$J/$s/net" "$W/$s/fit" "$W/$s/pred" $flag
    "${py[@]}" scripts/score_panel_sequence.py "$PAIR" "$REF" "$W/$s/pred" "$D/order" "$J/full/structure" "$W/$s/fit" "$W/$s/score" $flag
  done
done
u="$W/full"
for flag in --first ""; do
  "${py[@]}" scripts/decode_unique_panel.py "${base[@]}" "$J/full/net" "$u/fit" "$u/control" $flag
  "${py[@]}" scripts/score_unique_panel.py "$PAIR" "$REF" "$u/control" "$D/order" "$u/score" "$u/pred" "$u/fit" "$u/check" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_panel_coverage.py "$u/pred" "$u/score" "$u/control" "$u/check" "$D/order" "$u/coverage" $flag
done
```

The private files case_001.json through case_500.json follow the frozen development order. Only aggregates are distributed.

The [panel supervision study](part-auxiliary.md) tests whether learning panel identities and sewn endpoint counts at panel starts improves autonomous generation and whole-design verification.
