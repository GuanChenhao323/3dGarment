# S320. Correct counts help when supplied, independent count estimates do not

[Decision rule](command-total-decoding.md) · [scores](../reports/command_total_scores.csv) · [paired transitions](../reports/command_total_pairs.csv) · [gate](../reports/command_total_gate.csv)

All 500 development designs stay in the denominator. Every reader starts from the same 336 signed orders and 211 exact contours. One mapping has to work across every operation on the garment.

| Reader | Correct counts with signed order | All types | Also direction | Also values | Exact contour with values |
|---|---:|---:|---:|---:|---:|
| Emitted | 222 | 222 | 209 | 117 | 79 |
| Training mode | 179 | 179 | 169 | 112 | 76 |
| Type | 224 | 224 | 210 | 117 | 79 |
| Totals | 214 | 214 | 200 | 116 | 78 |
| Given both reference totals | 331 | 303 | 268 | 130 | 85 |

Totals gained one type set and lost eleven relative to Type, a difference of −2.00 percentage points (paired contour interval −3.38 to −0.75). Neither blind alternative met the gate. Among the 27 newly matched orders the original recovered nine type sets, Totals eight and Given 23. On 42 unfamiliar graphs the corresponding figures were zero, zero and four.

The diagnostic failed to realize the requested counts on 43 designs, five of which had correct signed order. Among 331 signed matches with feasible true counts, the constrained maximizer still misplaced types on 28. Compared with Emitted it gained 81 type sets and 13 complete signed programs with no losses at either endpoint. These are retrospective opportunities. Test a separate learned score before claiming that the counts can be inferred.

## Reproduction

After [S319](boundary-command-support-results.md#reproduction), with the same environment and private archives, run each stage without flags, with `--published`, with `--full`, then with `--full --published`. Complete the first stage before opening the references for the second.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.command_total_plans "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_command_totals "$star" "$paired" "$refs" "$(sha256sum "$star/command_total_plans/all/done.json"|cut -d' ' -f1)"
```

Prediction 800c9809 (pilot 00b42bf4, full c2413fc04ab648a86f0b7d75f5e52f8800fa49e4fe02d2dbdf10315bc343d1a4). Grade 4670f783 (pilot ed3fbc77, full e2f886884c85b5d462534f3a082b09c64390edb069276ae9bd074f4eea161e7b). Both full replays passed.
