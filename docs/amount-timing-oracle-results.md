# S331. Correct amounts helped most when they changed the starting drawing

[Plan](amount-timing-oracle.md) · [Independent grades](../reports/amount_oracle_scores.csv) · [Paired changes](../reports/amount_oracle_pairs.csv)

This diagnosis selects the 54 designs in [S328](early-program-errors-results.md) whose only program errors were numerical. It gives each condition the same privileged correction, taken from the independent reference at the original AA addresses. The intervention changes 236 gather ratios on 43 designs and 26 ease bounds on 11. All other commands remain unchanged. These results are conditional on the selected failures. They are not an estimate of autonomous generation quality.

| Group | Starting coordinates | Complete | Full program | Self pass | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gather (43) | Original, original requests | 43 | 0 | 43 | 0 | 0 | 0 | 6 | .7883 | 1.0000 |
| Gather | Late correction | 43 | 43 | 11 | 11 | 10 | 10 | 5 | .7867 | .9800 |
| Gather | Early correction | 41 | 41 | 43 | 40 | 35 | 35 | 5 | .8048 | .9856 |
| Ease (11) | Original, original requests | 11 | 0 | 11 | 11 | 3 | 0 | 0 | .8286 | 1.0000 |
| Ease | Late correction | 11 | 11 | 11 | 11 | 11 | 11 | 0 | .8284 | 1.0000 |
| Ease | Early correction | 11 | 11 | 11 | 11 | 11 | 11 | 0 | .8289 | 1.0000 |

Late changes only the numerical requests sent to the original projector. Early also uses them in the Coupled coordinate network. All 54 predictions were valid under both interventions. Independent matching was recomputed on each new drawing. Every later projection respected 10 mm in maximum vertex L1 movement from its own initial drawing. The two starting drawings themselves differed by more than 10 mm on 42 designs, reaching 142.864 mm.

The Late condition produced 21 joint successes. Early retained all 21 and added 25. All 25 gains kept the original initial match. The two changed transfers both lost completeness and passed jointly under neither intervention. Under the registered rule, Late remains viable because ten gather designs passed using just the corrected commands. The difference motivates [testing whether the original drawings admit the needed movement](amount-reach.md). Both interventions use unavailable information. Neither tests whether the requested ratios can be inferred from images.

## Reproduction

Use the [S324 paths](count-conditioned-drawings-results.md#reproduction) after [S328](early-program-errors-results.md#reproduction). Run the first line without flags for the first eligible witness and the eight-case pilot. Repeat with `--published`, then use `--full` for all 500 records and `--full --published` for numerical replay. The second line checks hashes and rebuilds the tables without rerunning the numerical solver.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.amount_timing_oracle "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.verify_assignment_studies "$star" amount d242cd6c30c98ea3f327d2d38d6830c7d8637c2ad098c3271754bd98b87dfd86
```

Code 1ea2ba11, first eligible rank 6 with replay digest e6188de2, pilot 2c355547, full d242cd6c30c98ea3f327d2d38d6830c7d8637c2ad098c3271754bd98b87dfd86.
