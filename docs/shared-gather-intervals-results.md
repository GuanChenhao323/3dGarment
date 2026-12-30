# S330. More individual gather hits did not yield more complete programs

[Plan](shared-gather-intervals.md) · [Score counts](../reports/shared_interval_scores.csv) · [Paired contrasts](../reports/shared_interval_pairs.csv) · [Decision](../reports/shared_interval_gate.csv)

We fitted a common visual encoder and a 96-dimensional embedding for each of 1,059 directed groups. Their concatenated features and elementwise product feed a shared network predicting 191 logits. Each logit scores whether one ratio will satisfy every training request within a group at 3 mm. We use binary cross entropy and equal total weight per supervised design. Training used 43,864 group observations from 6,488 of 10,000 training designs. Of these observations, 433 had no grid point inside their interval and contributed negative labels at all points. The direct image input uses 1,440 fixed features. Two 128-design pilots reproduced both sets of weights and losses from the same initialization. Full training used 20 epochs without checkpoint selection.

The [S324 AA](count-conditioned-drawings-results.md) vector at 2,430 variable gathers on 301 designs is the baseline. All methods use the same generated stitch pairs and directions. We kept all 500 designs, the original AA initial transfer and every other operation fixed. The assigned slots contain 1,984 directed groups. The prior vote maximizes continuous training interval support. Zero retrains without direct visual inputs, and Shift applies the trained visual model with its image input offset by 250. Both retain image information through the generated plan.

| Amount source | Gather hits | All command hits | Full program | Recovered | Lost |
|---|---:|---:|---:|---:|---:|
| Median | 228 | 8,456 | 99 | 0 | 0 |
| Prior | 266 | 8,494 | 96 | 1 | 4 |
| Zero | 281 | 8,509 | 96 | 1 | 4 |
| Shift | 256 | 8,484 | 95 | 0 | 4 |
| Visual | 304 | 8,532 | 96 | 1 | 4 |

Of 2,592 reference gathers, 1,236 had a corresponding generated stitch and 1,059 also carried the right type and direction. The 304 hits use the independent receiver and original 3 mm rule. They include fixed as well as variable gathers. The visual model gained 76 hits over Median, but the paired full-program change was −0.60 percentage points (95% contour-cluster interval −1.48 to +0.21). Against Zero the model gained one whole program and lost one. The 111 unfamiliar contours stayed at five full programs and the nested 42 unfamiliar graphs at zero in every condition. The comparison cannot support selecting the visual predictor. We did not generate new coordinates with its numbers. [S331](amount-timing-oracle.md) tests the effect of a separate privileged substitution.

## Reproduction

Use the private [S324 environment](count-conditioned-drawings-results.md#reproduction) and [S267 training archive](local-gather-vote-results.md#reproduction). Run training with `--first` twice to check the pilot, then without flags. For each subsequent line run without flags, then with `--published`, `--full` and `--full --published`. Execute from the repository root. Keep the model weights and per-design outputs on the server.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_shared_intervals "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_shared_intervals "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/shared_interval_fit/all/done.json"|cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_shared_intervals "$star" "$paired" "$refs" "$(sha256sum "$star/shared_interval_draw/all/done.json"|cut -d' ' -f1)"
```

Training e089049f, pilot 4884a7bf, full 018dcc9bed488286667d031cbe2ed45c25e74a4d120f29ac752601ae6e24fed5. Prediction b46d0b08, pilot aac6e975, full 2792de1690237e932a24cbaae290f3c56e2cb84712ca4c6defeda2356969cbcd. Evaluation 0305ff60, pilot 0e627667, full 8b8c54f3653728b9b01c1aaa17db120a1cd08076284b2847eb777f925bbad8ab.
