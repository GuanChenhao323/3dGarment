# Peak displacement and seam accuracy

[Protocol](port-peak.md) · [Changes](../reports/port_peak_steps.csv) · [Independent scores](../reports/port_peak.csv) · [Paired outcomes](../reports/port_peak_pairs.csv) · [Decision](../reports/port_peak_gate.csv)

S69 reused the [minimum-motion solver](assignment-ease.md) on every accepted development drawing with the same generated stitches. It minimizes the worst vertex or supported curve displacement bound, then minimizes total vertex movement at that bound. Uniform allows up to 2.99 mm per instruction. Reserve tightens only predicted ease to 0.99 mm. The two policies coincide when every instruction is equality. The comparison below attaches the same predicted Late list even to the original and equalized coordinates.

| Coordinates on 500 images | T2 | Verified | Correct attached list and verified | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|
| Original | 11 | 10 | 9 | .756961 | .812257 |
| Complete | 111 | 76 | 68 | .756826 | .809614 |
| Minimum peak, Uniform | 104 | 72 | 64 | .756884 | .808832 |
| Minimum peak, Reserve | 110 | 74 | 66 | .756813 | .809253 |
| Minimum peak, equality | 93 | 58 | 49 | .756939 | .811572 |

Across 145 replanned Late drawings the sum of per-design maximum vertex motions fell by 455.468 mm under Uniform and 448.623 mm under Reserve. Neither produced a larger peak vertex displacement at micrometre precision. There were no fallbacks. Both variants retained the same 38 T1 failures as raw. The uniform bound lost four joint successes against Complete and gained none. The ease reserve recovered two of those four and six T2 passes over Uniform without new losses on either measure. One of 111 unfamiliar contours passed jointly under Reserve, zero under Uniform. Both had zero successes among 42 unfamiliar graphs.

Reserve gained 17 and lost zero complete programs against matched minimum-peak equality with the same proposed list attached. The grouped difference was +3.40 percentage points [0.22, 8.42]. For verification alone the difference was +3.20 points [−0.43, 8.46]. Requesting and scoring equality as the list instead gave 36 joint successes. These are exploratory comparisons on reused development images.

Neither method passed the registered checks. Reserve lost .003003 mean F1 relative to raw, despite reducing peak movement. Keep Complete as the comparison point, with its own fidelity shortfall disclosed. Stop this series of solver variants and address [proposal coverage](port-recombine-results.md).

With the [server variables](port-panel-results.md#replay), replay as below. For fresh runs substitute `--first` and then no flag on each line.

```bash
"${cpu[@]}" "$s/port_peak.py" "$ft" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_port_peak.py" "$ft" "$star" "$paired" "$refs" --published
```
