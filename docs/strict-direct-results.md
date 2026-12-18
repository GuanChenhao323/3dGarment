# Changing the rule source while holding drawing fixed

The [previous selection test](program-closure-fallback-results.md) gave Direct an advantage over a learned ratio. We [held the formula fixed](strict-direct-sources.md) and varied which instructions determined the requested lengths and which decided whether to accept the resulting outline. Every source uses exactly the same 8B Program scaffold, predicted stitch addresses and geometric mean for each pair. No method receives the target graph. These are paired interventions on a single generator, with the original 32 rejections among all 500 inputs.

- **Equality** draws every seam at equal length and declares equality everywhere.
- **Lookup** retrieves the rule at the generated address from training.
- **Rotated** borrows predictions from other generated designs at the same local address when available.
- **Predicted** uses the full emitted operation. It reproduces Direct case by case.
- **Zero ease** uses the predicted declarations, including the permitted amount of ease, but draws equal lengths at predicted ease stitches. Gather requests remain in effect.

Every proposal is tested twice. **Own** uses that source's declarations for both the candidate and original. **Shared** uses the emitted declarations for both. The candidate must pass cutting and satisfy its selector within 3 mm. An original already meeting these conditions stays unchanged. This design does not let either selector inspect the reference. Both tests use the same sealed proposals.

![Whole-design checks under two selectors](../paper/strict_sources.svg)

## Results on the development set

Clean success requires complete independent correspondence, directed residuals within 3 mm, T2 and no cutting failure. Joint success also requires the selector's declarations to be correct and satisfied. The common probe scores the emitted declarations on the chosen shapes for both selectors. The last two columns give means over all 500 inputs. The original passed 58 clean checks and 50 joint checks using the emitted program. Vertex motion can reach 40 mm, with no subsequent projection.

| Selection | Source | Switches | >10 mm | T2 | Cut failures | Clean | Joint | Common probe | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Own | Predicted | 153 | 84 | 130 | 10 | 82 | 68 | 68 | 0.67122 | 0.61485 |
| Own | Equality | 183 | 94 | 139 | 11 | 67 | 32 | 52 | 0.66979 | 0.61370 |
| Own | Lookup | 164 | 94 | 120 | 10 | 77 | 62 | 65 | 0.67191 | 0.61245 |
| Own | Rotated | 143 | 86 | 106 | 10 | 68 | 58 | 60 | 0.67095 | 0.61509 |
| Own | Zero ease | 153 | 94 | 134 | 10 | 85 | 68 | 68 | 0.67107 | 0.61471 |
| Shared | Predicted | 153 | 84 | 130 | 10 | 82 | 68 | 68 | 0.67122 | 0.61485 |
| Shared | Equality | 49 | 25 | 124 | 11 | 77 | 64 | 64 | 0.67352 | 0.61691 |
| Shared | Lookup | 45 | 10 | 117 | 11 | 74 | 65 | 65 | 0.67338 | 0.61620 |
| Shared | Rotated | 51 | 16 | 117 | 11 | 76 | 65 | 65 | 0.67343 | 0.61637 |
| Shared | Zero ease | 153 | 94 | 134 | 10 | 85 | 68 | 68 | 0.67107 | 0.61471 |

With source-specific selection, Predicted gained six clean designs and lost one against Lookup. It gained 23 and lost eight against Equality. The latter had nine **more** T2 passes than Predicted, so the direction of the comparison changes when we require a complete reference assignment and all lengths to pass. Relative to Rotated, Predicted gained 14 clean successes and lost none.

Changing only the selector raised Equality from 67 to 77 clean successes and Rotated from 68 to 76. Lookup fell from 77 to 74. Predicted still led these three controls under shared selection. The shared selector accepted far fewer of their candidates. The common movement cap does not imply identical realized changes. In particular, Predicted moved 84 designs beyond 10 mm compared with ten for Lookup under shared selection.

**Equality at ease stitches is a useful counterexample.** Zero ease gained four clean successes and lost one against Predicted, with exactly the same 68 joint successes. The original permission permits equality. The data do not justify treating its upper limit as a target amount of extra fabric. Drawing every stitch at equality is a separate intervention that also discards gather ratios and, under its own selector, the rule types.

## Repeated designs

As a supplementary sensitivity check, we resampled reference topologies in pairs, keeping all designs of a given topology together. The key follows boundary order, sewing partners and orientation without using panel names, coordinates or curve families. A second grouping collapses consecutive unsewn runs. We used 10,000 draws with seed 1212 and recomputed the difference in success rates over the resampled designs. The percentile intervals are descriptive, without adjustment for the many development comparisons. They measure variation across these topologies and do not capture training randomness. A rotated donor can also link different groups.

There were 325 exact topologies with up to 23 designs each. Collapsing unsewn runs yielded 267 groups with up to 37 designs. All differences below are Predicted minus the indicated control in percentage points under source-specific selection.

| Control | Clean difference | Exact topology 95% interval | Collapsed runs 95% interval | Exact groups with net gain / loss |
|---|---:|---:|---:|---:|
| Equality | +3.00 | −1.93 to +9.05 | −1.88 to +9.54 | 6 / 4 |
| Lookup | +1.00 | −0.20 to +2.48 | 0.00 to +2.36 | 4 / 1 |
| Rotated | +2.80 | +1.22 to +4.63 | +0.87 to +4.79 | 11 / 0 |
| Zero ease | −0.60 | −1.31 to 0.00 | −1.45 to 0.00 | 0 / 3 |

The count screen passed under both selectors. The clearest evidence is for matching the proposed instructions to the current design compared with rotating them. Even that intervention may affect whether a proposal is selected. The estimates against both simple controls include zero under exact topology grouping. One topology supplied 11 of the net 15 additional clean successes against Equality. A strong claim of general improvement over simple rules would need more evidence. This experiment holds the generator fixed and does not answer whether a separate geometry-only generator with the same training budget is inferior.

## Reproduction

Start with the archived [source interventions](direct-balance-controls.md) and [strict decisions](program-closure-fallback-results.md#reproduction). Repeated length vectors share one realization. Evaluation reuses sealed matches for the original and previous Direct drawings and rematches each distinct newly selected shape. The scorer checks that every previous Direct decision reproduces its individual outcomes. Private archives retain ranks, candidate coordinates, decisions and the new assignments. See the [run log](../reports/daily/2026-12-18.md) for hashes.

```bash
nice -n19 "$py" -B scripts/draw_strict_sources.py "$Validation" "$Peers" --first
nice -n19 "$py" -B scripts/draw_strict_sources.py "$Validation" "$Peers"
nice -n19 "$py" -B scripts/grade_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers" --first
nice -n19 "$py" -B scripts/grade_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/grade_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers" --published
nice -n19 "$py" -B scripts/cluster_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers" --first
nice -n19 "$py" -B scripts/cluster_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/cluster_strict_sources.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers" --published
"$py" -B scripts/plot_strict_sources.py
```

[Scores](../reports/strict_source_scores.csv) · [Paired changes](../reports/strict_source_pairs.csv) · [Screen](../reports/strict_source_gate.csv) · [Cluster estimates](../reports/strict_source_clusters.csv)
