# S309. Transferring the correction to generated pairs

[Protocol](generated-zones.md) · [Code](../experiments/assembly/generated_zones.py) · [Audit](../experiments/assembly/check_generated_zones.py) · [Counts](../reports/generated_zones.csv) · [Changes](../reports/generated_zone_changes.csv) · [Paired trials](../reports/generated_zone_pairs.csv) · [Decision](../reports/generated_zone_gate.csv)

We returned to the seven Program drawings where executing the image model's commands and executing Procedure yielded different 2D verification outcomes. Each projection kept its archived placement and mesh. The [source trial](terminal-zones-results.md) selected Rigid. Before testing it, we checked the unmodified solver at frames 0, 10, 20 and 30 against both variants' original coordinates at stored precision on every initially clear trial.

Two pairs had initial intersections on both sides. They remain failures out of seven. On the five other pairs, each arm had 2,000 substep endpoints in the gravity-free window. Rigid left every checked endpoint clear, used no whole-step fallback and met the individual body and strain limits on all ten trials. The two instruction sources passed on exactly the same three designs. Neither passed on the other four. Grouping by which variant verified in two dimensions gave the same paired counts.

| Command source | Intersecting endpoints before intervention | Corrected steps | Median change in final mean gap | Worst increase in final mean gap | Worst increase in peak gap | Qualifying designs, Original → Rigid |
|---|---:|---:|---:|---:|---:|---:|
| Emitted | 1,222 | 778 | −0.007 mm | 1.444 mm | 22.943 mm | 0 → 3 |
| Procedure | 1,350 | 613 | +0.020 mm | 5.798 mm | 11.065 mm | 0 → 3 |

On two of the five initially clear pairs each arm exceeded the +0.1 mm mean-gap limit. At frame 39 the corrected mean gap averaged 20.040 mm for Emitted and 21.731 mm for Procedure across the five. Endpoint clearance still leaves open seams. The three jointly qualifying pairs met the threshold for a [full gravity run](gravity-zones.md) on the original seven pairs. These results do not identify an advantage for either command source.

## Reproduction

Use the CPU environment from [S308](terminal-zones-results.md#reproduction) and the prior [paired archives](discordant-assembly-results.md). The pilot selects the first pair in archive order with clear initial placement on both sides. It is rerun before the remaining six pairs.

```bash
sim=(experiments.assembly.generated_zones "$val" "$addr" "$refs" "$star")
"${cpu[@]}" -m "${sim[@]}" --first
"${cpu[@]}" -m "${sim[@]}"
"${cpu[@]}" -m experiments.assembly.check_generated_zones "$star" --published
"${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_generated_zones*.py
```

Use `--published` on the simulation command for a complete rerun. The audit alone checks signatures, pair identity, archived initial intersections, substep records, qualification and published aggregates. Pilot receipt `0ff3fa5373cea53a9647c5f679de8c56b444ea3edf4dd65348b3df323ae57eb1`. Full receipt `6f158c64fa03cc55645300e8bdb4d8e3a91350a594665b3135edb5e82aa557c8`.
