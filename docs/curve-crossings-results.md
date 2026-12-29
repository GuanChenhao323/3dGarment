# S280. More than half the original crossings survive straight edges

[Protocol](curve-crossings.md) · [Implementation](../experiments/structure/curve_crossings.py) · [Counts](../reports/curve_crossings.csv) · [Original crossing overlap](../reports/curve_crossing_overlap.csv)

Of the 25 panels flagged for self-intersection after solving, 14 still crossed with all edges replaced by straight chords. Twelve of these 14 also crossed when we supplied the intended edge classes and control parameters. Changing just the vertices to the intended ones cleared all 14. The registered decision therefore prioritizes the positions of the vertices.

## Crossed substitutions

The 42 development designs have 828 panels and 2,194 sewn pairs. The Coupled drawing already receives the intended layout and directed commands. Solved means the original 10 mm projection is complete. The substitutions below are independent geometric checks with no additional optimization. All counts refer to designs unless marked as panels or seams.

| Vertices | Edge descriptions | Crossed panels | Original retained | New | Failed cuts | Seams over 3 mm | All intended lengths | Also cut | Complete rematch |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | Raw | 25 | 25 | 0 | 25 | 70 | 27 | 16 | 5 |
| Raw | Straight | 23 | 14 | 9 | 29 | 279 | 2 | 2 | 5 |
| Solved | Solved | 25 | 25 | 0 | 25 | 27 | 36 | 17 | 5 |
| Solved | Straight | 23 | 14 | 9 | 29 | 256 | 2 | 2 | 5 |
| Solved | Reference | 19 | 15 | 4 | 29 | 185 | 3 | 3 | 7 |
| Reference | Solved | 6 | 3 | 3 | 10 | 269 | 1 | 1 | 27 |
| Reference | Straight | 1 | 0 | 1 | 16 | 299 | 1 | 1 | 21 |
| Reference | Reference | 0 | 0 | 0 | 14 | 95 | 14 | 10 | 42 |

Each retained flag denotes the same panel, which can have multiple crossings in different places. The detector checks proper intersections after flattening and decimation. The matrix diagnoses the specific T1 implementation. These substitutions do not contribute additional joint passes.

Taking the curves away removed eleven of the original failures, yet introduced nine elsewhere. On six originally affected panels, substituting either vertex positions or curve descriptions separately removed the flag, as did replacing curves by chords. This cautions against attributing every crossing to one factor. The original projection reduced the number of seam errors by 43 with no change in the set of flagged panels. Supplying the reference vertices removed 22 original crossing flags but raised the number of length errors from 27 to 269. This motivates testing [length-preserving moves](cut-reflection.md).

## Replay

Use the [S279 environment and archives](panel-feedback-replay.md) at commit `7211d711`. The pilot includes one of the 42 new graphs. The remaining seven pilot ranks are excluded from these tables. In the full run the other familiar designs carry only their archive links.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.curve_crossings "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.curve_crossings "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.curve_crossings "$star" "$paired" "$refs" --full
sha256sum "$star/curve_crossings"/{first,all}/done.json
```

Pilot receipt `b593c6ba9fb8489926db59e0b817c41a34ea4868308a52a9ec058cf2babe464b`. Full receipt `d6463269206ed1da418b804fa51e4bbdfaa51f80e537dfaea2c65e0317dffb3f`.
