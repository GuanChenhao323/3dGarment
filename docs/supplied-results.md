# What would correct gather instructions recover?

This [privileged diagnostic](supplied-requests.md) uses 181 of 500 development images. The frozen Prior drawing had a complete assignment on these 181. We retain the 319 excluded rows and never count them as successes. Only four of 111 unseen targets are eligible. No score here measures a deployable predictor or covers arbitrary panel topology.

The reference gives 2,413 equalities, 326 ease instructions and 352 gathers at the fixed addresses. The generator supplies all panel shapes, initial vectors and pairs. In every arm we approximate ease by equality. Role supplies gather presence and donor, with 1.10 for missing amounts. Amount supplies a ratio only on a correctly identified gather and donor. Both supplies every gather with its true direction and amount. We run simultaneous closure, the same final solve, and fresh independent matching on each distinct output. All satisfy their own programs.

| Supplied information | All fixed pass | Complete on rematch | T2 | Verified | Exact and verified | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 112 | 174 | 115 | 109 | 76 | .8274 | .9916 |
| Amount | 155 | 173 | 157 | 144 | 102 | .8277 | .9898 |
| Role | 123 | 174 | 123 | 118 | 82 | .8275 | .9896 |
| Both | 181 | 173 | 176 | 163 | 114 | .8277 | .9870 |

All figures use 181 designs. T2 alone can pass incomplete or uncuttable drawings. The [paired changes](../reports/supplied_pairs.csv) show 35 gains and no losses in verification for Amount, nine gains and no losses for Role, and 54 gains and no losses for Both relative to the prediction. Among 62 nonmodal designs, the same four verification counts are 1, 36, 4 and 49. All 35 Amount gains are on the 44 nonmodal designs with the right roles. In that subset Amount fixes all 164 fixed-address violations yet six drawings fail cutting and two lack a complete new assignment.

Both satisfies all 3,091 original matches, but fresh matching leaves eight designs incomplete. Ten more fail the cut check. Mean per-design maximum vertex motion relative to Free increases from 18.61 to 23.97 mm. This includes initial construction, which precedes the final 10 mm projection. Reference instructions alone cannot restore every garment even on these selected complete designs. A reference assignment can itself be wrong.

![First failed check on the selected designs](../paper/supplied.svg)

An additional [local rigid motion](rigid-link-results.md) corrects six of the ten cut failures on the privileged drawings. Its independent effect on autonomous verification is just one gain across 500 inputs.

## Reproduction

Use the same private inputs as [simultaneous closure](simultaneous-results.md). The [script](../scripts/supply_simultaneous.py) stores per-design decisions, traces and checksums. [Scores](../reports/supplied_scores.csv) include all first failure reasons. The fixed and harmed columns in this table refer to the final solver relative to its own initial drawing. Use the paired table above for comparisons across arms.

```bash
for flag in --first ""; do
  python -B scripts/supply_simultaneous.py "$PAIR" "$REF" "$Vec" "$Base" "$Root" ${flag}
done
```
