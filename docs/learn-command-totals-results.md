# S321. Image-conditioned counts improve command recovery on development plans

[Protocol](learn-command-totals.md) · [Scores](../reports/command_count_scores.csv) · [Paired transitions](../reports/command_count_pairs.csv) · [Decision](../reports/command_count_gate.csv)

On 10,000 training layouts, 8,811 allowed multiple pairs of counts. Across layouts the pooled residual alphabet contained 857 pairs. The two heads used 11,680 visual inputs and 3,050 structural indicators. Both reproduced their 128-design pilot weights and losses on retraining. They used the same initialization and batch order for 18 epochs. Both models received the training layout during fitting and generated layouts at prediction. No test-time fallback was needed.

| Reader | Correct counts with signed order | All types | Also direction | Also values | Exact with values |
|---|---:|---:|---:|---:|---:|
| Original | 222 | 222 | 209 | 117 | 79 |
| Type | 224 | 224 | 210 | 117 | 79 |
| Layout | 204 | 203 | 189 | 120 | 81 |
| Shift | 160 | 159 | 150 | 108 | 71 |
| Aligned | 235 | 234 | 217 | 122 | 82 |

Each row uses the same 500 development images. Compared with Type, Aligned gained 31 complete sets of operation types and lost 21 (+2.00 percentage points, contour-cluster 95% interval −0.85 to +4.91). At full numerical agreement it gained six and lost one (+1.00, 0 to +2.02). The gain in type sets over Layout was 6.20 points (+2.11 to +10.52), over Shift 15.00 (+10.32 to +19.80). Both controls still receive indirect visual information. The primary interval includes zero. The predeclared exploratory rule allows a transfer study.

On 111 unfamiliar contours, full signed programs increased from four with Type to seven with Aligned. On 42 unfamiliar connection graphs the counts were zero and one. Only seven of the 42 had the necessary signed order. This evaluation includes no coordinate projection. Test on already drawn Height patterns.

## Reproduction

After [S320](command-total-decoding-results.md#reproduction), run the training line twice with `--first` for deterministic pilot comparison and once with no flag for the full fit. For each subsequent line use no flags, `--published`, `--full`, then `--full --published`. Seal the predictions before grading.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_command_counts "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_command_counts "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/command_count_fit/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_command_counts "$star" "$paired" "$refs" "$(sha256sum "$star/command_count_plans/all/done.json"|cut -d' ' -f1)"
```

Training 5fa30aa6, pilot 88be02bb and full e08bf38588993183fe81a04946eb7e2ba48c33ba85be2339a2ff8ef7a9c1f4ea. Predictions 9b9aa033, pilot f3b6e50b and full 53c7b1e78a95e6a2d1d1d558e68aa31a9a12d119edfba2aab4691a00bbd9332e. Grade 069cb7eb, pilot e8bf01b5 and full c1aa92a761c752ee88ef2904ee1b9724f59fa662f7010590b9d0942656ba63fd.
