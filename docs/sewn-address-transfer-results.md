# Counting only sewn edges helps complete commands on training holdouts

[Protocol](sewn-address-transfer.md) · [Counts](../reports/sewnslot_counts.csv) · [Paired changes](../reports/sewnslot_pairs.csv) · [Correspondence audit](../reports/sewnslot_drift.csv)

Fit both tables on 241,811 stitches from ranks 1–8,000. The shadow planner did not train on the 2,000 images evaluated here. Each cell counts whole designs out of 2,000, including failed matches. A full hit requires one consistent oriented match including flips, operation, direction and the existing 3 mm amount check.

| Input | Signed orders | Correct types, Named → Ordinal | Correct directed roles | Full |
|---|---:|---:|---:|---:|
| Supplied structure | 2,000 | 877 → 946 | 835 → 909 | 441 → 499 |
| First generated proposal | 1,178 | 649 → 679 | 606 → 641 | 369 → 400 |
| Earliest order match of four, reference assisted | 1,345 | 708 → 739 | 658 → 693 | 394 → 429 |

The first proposal gained 35 full hits and lost four, a change of +1.55 percentage points (95% grouped bootstrap +0.24 to +3.68 across 732 signed orders). Directed roles gained 59 and lost 24 (+1.75 points, −0.06 to +4.05). All 8,000 prior order flags reproduced. Neither method can change the order.

On the reference-assisted selection, 30,357 stitches in 1,076 designs had a unique directed correspondence. We excluded 2,536 ambiguous stitches from the transition analysis. Switching from supplied to generated addresses broke 652 Named roles on 211 designs and repaired 434 on 177. Ordinal broke 533 and repaired 200. Its net local deterioration was actually larger (333 vs 218). Its advantage on supplied structures suggests that pooling training examples may matter. These local counts cannot explain whole-design gains by themselves. The whole-design check permits any consistent mapping.

Both [decision criteria](../reports/sewnslot_gate.csv) passed. [Transfer the fixed address change](sewn-address-development.md) and separately test learning from generated addresses with matched label counts. No drawing quality or T2 conclusion follows.

## Replay

Use the private inputs in [shadow replay](heldout-choice-replay.md). Run from the repository with the root, scripts and GarmentCode on PYTHONPATH. For each stage run with `--first`, then without it. Use `--published` on completed archives to recompute every case and compare the tables.

```sh
python -B experiments/structure/study_sewn_addresses.py "$paired" "$star" predict
python -B experiments/structure/study_sewn_addresses.py "$paired" "$star" grade
```

Prediction and grade receipt prefixes are d619c15d and 6b9ef802. Keep individual records on the server.
