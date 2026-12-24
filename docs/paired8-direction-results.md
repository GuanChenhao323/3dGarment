# Checking direction leaves the 8B verification counts unchanged

[Protocol](paired8-direction.md) · [Scores](../reports/paired8_direction.csv) · [Paired changes](../reports/paired8_direction_pairs.csv) · [Implementation](../experiments/structure/paired8_direction.py)

We used each policy's own stored geometric assignment. We checked the original endpoint transfers on all 141 complete Geometry and 126 complete Program inputs and the final transfers on every verification. All complete initial maps preserved panel membership, the next sewn edge around the panel, stitch partners and flips, agreeing with the [earlier initial counts](../reports/interval_matching.csv). Every verified drawing retained those properties after projection. Verified and Joint counts therefore stay the same on all seven arms. Raw has no Joint test. This result differs from the [Vector study](vector-intervals-results.md), where four verifications failed a direction check.

| Arm | Verified | Joint | Matched after solving or raw | Opposite flip | Original F1 | F1 requiring flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry raw | 59 | – | 7,823 | 24 | .634299 | .632880 |
| Geometry Equal | 65 | 34 | 7,657 | 22 | .626414 | .625017 |
| Geometry Procedure | 76 | 63 | 7,680 | 24 | .626655 | .625196 |
| Program raw | 58 | – | 7,632 | 17 | .617298 | .616261 |
| Program Equal | 59 | 32 | 7,500 | 19 | .612879 | .611717 |
| Program Procedure | 73 | 58 | 7,472 | 19 | .609740 | .608588 |
| Program Emitted | 76 | 64 | 7,485 | 19 | .610480 | .609318 |

Each mean uses the full 500 inputs and gives zero to rejected generations. Flip-aware F1 checks the two assigned edges and their orientation but ignores cyclic order. The stitch counts in the table pool the matched stitches and cannot be used to reconstruct the mean of per-design F1.

Against raw Geometry, Program Emitted changed F1 by −.023819 [−.046183, −.002023] under the original convention and −.023562 [−.045832, −.001723] when requiring flip. Against Geometry Procedure the latter difference was −.015878 [−.038059, +.005846]. The two methods still split the signed verifications 15 to 15 on discordant designs. These are paired development intervals. The flip test leaves the structural fidelity question open. We next [account for unmatched stitches](stitch-f1-loss.md).

## Replay

Use the [development inputs](assembly-substeps-results.md) with the private study root. The command checks eight inputs before repeating those eight as part of all 500. Omit `--published` only for a fresh archive.

```bash
"${cpu[@]}" -m experiments.structure.paired8_direction "$val" "$addr" "$refs" "$star" --published
```

Code cd3b5c4d. First eight 46238a5191f773c5c98f40892cd3f6134318cfabf98eb926e7e7ab9ed7fe08b7. Full 0b4696febae1c7203d3e8bf0fce3e653bca8643e165e3464319df68844433150.
