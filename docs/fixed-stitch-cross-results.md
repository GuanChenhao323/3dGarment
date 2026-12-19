# What changes when the outline head changes?

[Protocol](fixed-stitch-cross.md) · [paired counts](../reports/curvecross_counts.csv) · [transitions](../reports/curvecross_changes.csv) · [design intervals](../reports/curvecross_intervals.csv)

The [original three models](curve-assignment-results.md) use the same predicted plans and instructions. All 500 designs gave valid outputs for each. Graph had 8,936 independently matched stitches within tolerance after projection, compared with 8,879 for Shape. The 57 additional passing stitches might reflect either improved geometry or a change in which references were matched.

## A two-by-two check

The rows hold final geometry fixed. The columns hold the assignment of reference requirements to generated stitches fixed. Each entry counts matched stitches within 3 mm. Unmatched reference stitches contribute zero. Only diagonal entries use each model's own independent matching procedure.

| Final geometry | Shape assignment | Graph assignment |
|---|---:|---:|
| Shape | 8,879 | 8,936 |
| Graph | 8,881 | 8,936 |

At fixed Shape assignments Graph corrected five stitches and broke three. At fixed Graph assignments it corrected three and broke three. Averaging the two differences gives **one additional passing stitch from geometry** and 56 from changed correspondence. Correspondence changed on 164 designs. This is a decomposition of a score, with no change to the official assignments or acceptance rule.

| Comparison | Geometry contribution | Correspondence contribution | Net | Paired 95% interval for geometry, seams/design |
|---|---:|---:|---:|---:|
| Graph vs Shape | +1 | +56 | +57 | −.007 to +.011 |
| Graph vs Free | +4.5 | −30.5 | −26 | −.015 to +.033 |
| Shape vs Free | +5 | −88 | −83 | −.014 to +.032 |

Half units arise from averaging two orders. Intervals for **all three total effects** also include zero. The correspondence results do not imply that any assignment selected by a model is true by construction. Improving the independently matched coverage of intended seams is itself a goal. The cross measures the sensitivity of the result to the definition of correspondence.

## Whole designs

Graph gained three independent verifications over Shape and lost three. All gains accompanied a newly complete assignment. Two losses accompanied loss of complete matching. The remaining loss had the same complete reference correspondence under both heads and a new cutting failure. Graph introduced nine cutting failures and resolved six across the entire cohort. The verified count stayed at 117. Joint success gained two and lost one. Keep the prior decision and test the frozen [margin comparison](orbit-training.md) under the same independent endpoint.

## Reproduction

Use the same private root and single-thread environment as [the curve training comparison](../paper/reproduction.md#incidence-compatible-curve-training). Run the first two commands on fresh output directories and the last command to recompute the sealed audit.

```bash
nice -n19 "$py" -B scripts/fixed_stitch_cross.py "$root" curve --first
nice -n19 "$py" -B scripts/fixed_stitch_cross.py "$root" curve
nice -n19 "$py" -B scripts/fixed_stitch_cross.py "$root" curve --published
```

Pilot and full receipt prefixes are `0d88dca5` and `73ff10e8`. The public tests independently reconcile the resulting tables with the archived original score and transition counts.
