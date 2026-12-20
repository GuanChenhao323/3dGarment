# Cloth crossings appear during sewing on source patterns

[Archived onset protocol](assembly-crossings.md) · [First observations](../reports/crossstage_onset.csv) · [Time series](../reports/crossstage_frames.csv) · [Four controls](assembly-forces.md) · [Controlled outcomes](../reports/sewforce_counts.csv) · [Paired patterns](../reports/sewforce_outcomes.csv)

The same seven designs had different 2D verification outcomes under [two programs applied to the same generated drawing](discordant-assembly-results.md). Each has an original source pattern as well. We first asked when the archived cloth started to intersect itself. Then we tested whether the source cloth would intersect without a body or without a sewing force.

![First intersections and sewing under four controlled conditions](../paper/assembly_forces.svg)

## Initial placement, sewing and gravity

We reconstructed all 21 CPU runs at the original 25 mm meshing scale, including virtual vertex equivalence along the seams. At each saved state we counted intersecting triangle pairs with CGAL, excluding those sharing a vertex after virtual sewing. All five previously measured states per trajectory matched the archive. The [Warp implementation](../sewable/pipeline/xpbd_warp.py) accumulates body, vertex–triangle and vertex–vertex responses in a common counter and records a constant zero in the self-contact history. Those fields cannot separate contact types. The original intersection results and this follow-up both use the saved coordinates.

One source started with a nonlocal intersection. On all six others we first observed one by frame 30, while gravity was off. On each generated arm two started intersecting, four more intersected before gravity and one had no intersection at any saved state. We cannot rule out events between snapshots. Among 4,053 intersecting face pairs at the last frame across the seven sources, only 35 also intersected at a sampled state up to frame 30. Matching indices denote recurrence and do not establish continuous contact. The first crossing does not by itself explain the final failures.

## Controlled sewing on original patterns

We simulated each source in four conditions through frame 39 with no gravity. The original setting reproduced all 28 archived position arrays at frames 0, 10, 20 and 30 in stored precision. The body control omitted the procedural collider. To remove sewing, we suppressed the entire group of distance projections after assembling the cloth constraints. We kept the node equivalences used for self-collision exclusions and evaluation. Internal forces and self-collision were active throughout.

| Initially clear source patterns | Any crossing / 6 | Within a panel | Across panels | Median first frame | Median affected frames / 40 | Median mean gap at 39 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Sewing and body | 6 | 6 | 6 | 4 | 31 | 23.14 |
| Sewing alone | 6 | 6 | 6 | 4 | 34 | 1.01 |
| Body alone | 0 | 0 | 0 | — | 0 | 231.37 |
| Neither | 0 | 0 | 0 | — | 0 | 231.37 |

All six exhibited the same four-way outcome. The initially intersecting source showed the same incidence pattern over frames 0–39 after placement. In particular, removing the collider let the seams close much more closely while cloth still intersected. Removing the sewing projections left a large opening. These comparisons implicate the sewing phase in this solver on the selected patterns. They do not identify a particular collision defect or establish any advantage of the generated programs. No projection-free control delivers a sewn garment.

## Removing carried velocity reduces closure

[Intervention](assembly-reset.md) · [Results](../reports/sewreset_counts.csv) · [Milestones](../reports/sewreset_milestones.csv)

The sewing correction clamp limits a projection. The next substep can also move vertices through the velocity reconstructed after projection. Reset makes the multiplier on that prediction exactly zero at each of the 400 substeps. The double precision reciprocal of the configured step is 600. Its product with the step falls just below one. We used the next higher representable value, 600.0000000000001, to make the clamped multiplier exactly zero. The change applies only to these zero-gravity diagnostics.

| Initially clear sources | Crossings, original → Reset | Median mean gap at 39 (mm) | Reached half the starting mean gap | Reached one tenth |
|---|---:|---:|---:|---:|
| Sewing and body | 6 → 1 | 23.14 → 125.14 | 6 → 0 | 3 → 0 |
| Sewing alone | 6 → 0 | 1.01 → 122.64 | 6 → 1 | 6 → 0 |

None of the six met its original frame 39 mean gap within the 1 mm allowance under either condition. With the body present, three original runs reached half the initial gap before any observed intersection. No Reset run did so. We therefore reject Reset for initialization under the same time budget. This also leaves the effect of retained velocity at equivalent closure unresolved. The seventh source, initially intersecting, had no observed crossings during Reset but ended with a 109.53 mm gap under each condition.

## Preserving whole-panel motion

[Protocol](assembly-rigid.md) · [Velocity projection](../scripts/check_panel_velocity.py) · [Counts](../reports/panelvel_counts.csv) · [Milestones](../reports/panelvel_milestones.csv) · [Decision](../reports/panelvel_gate.csv)

Clearing all velocity also removes the motion that brings entire panels together. Following [Müller et al., §3.5](https://matthias-research.github.io/pages/publications/posBasedDyn.pdf#page=5), we fitted a translation and infinitesimal rotation to the vertex velocities of each cut panel separately, weighting by vertex mass (Rigid). Translate kept only each panel's mean velocity. Both interventions occur after position correction at each substep. Positions remain deformable. The pilot reproduced every archived frame of the original and zero-velocity controls with and without the body. Tests compared the projection with a separate least-squares fit and checked linear and angular momentum before the original damping and speed clamp.

| Initially clear sources with body | Any crossing / 6 | Median affected frames | Median gap (mm) | Within gap budget | Within budget and at most half the affected frames | Within budget and clear |
|---|---:|---:|---:|---:|---:|---:|
| Original | 6 | 31 | 23.14 | 6 | 0 | 0 |
| Reset | 1 | 0 | 125.14 | 0 | 0 | 0 |
| Rigid | 5 | 21.5 | 21.19 | 3 | 1 | 0 |
| Translate | 6 | 20 | 18.39 | 4 | 2 | 0 |

Each design's gap budget equals its own original frame 39 mean plus 1 mm. The lower median gap for Rigid conceals three individual misses. All six reached half their initial mean gap under Original, Rigid and Translate. Three, two and one respectively reached that point without an observed crossing. Three designs reached a tenth of their starting mean gap under each method, all with crossings by then. Without the body both filters led to crossings in all six. The initially intersecting seventh design also crossed in both variants. Neither filter qualified for a new initialization experiment. We stop velocity-only trials.

## Reproduction

Use the CPU setup and private paths of [the source study](assembly-support-results.md). All commands use the original fixed solver and development references. For a fresh output directory, retain the predecessor archives and run the pilot followed by the full study in the order below. To check the completed study, use only the published replays. The replay reads archived coordinates and reconstructs scores without new simulations.

```bash
cpu=(nice -n19 "$py" -B)
for script in audit_assembly_crossings check_assembly_forces check_assembly_reset check_panel_velocity; do
    cmd=("${cpu[@]}" "scripts/$script.py" "$val" "$addr" "$refs" "$star")
    "${cmd[@]}" --first
    "${cmd[@]}"
done

for script in audit_assembly_crossings check_assembly_forces check_assembly_reset check_panel_velocity; do
    "${cpu[@]}" "scripts/$script.py" "$val" "$addr" "$refs" "$star" --published
done
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_assembly_{crossings,forces,reset}.py tests/test_panel_velocity.py
"${cpu[@]}" scripts/plot_assembly_forces.py
```
