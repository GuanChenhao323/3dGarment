# A distance-dependent assignment margin improved matching but missed the development gate

[Screen](orbit-margin.md) · [Training decision](orbit-training.md) · [Generation and verification](../reports/orbit_scores.csv) · [Paired contrasts](../reports/orbit_pairs.csv) · [Graph intervals](../reports/orbit_clusters.csv)

## Comparison

The training loss compares the minimum cost of a sewing-incidence-preserving assignment with that of an unrestricted assignment. For the second minimum only, Flat subtracts 3 mm from the cost of assigning a panel outside its graph orbit. Adaptive subtracts the smaller of 3 mm and one quarter of the distance from that target to the closest permissible target. A geometrically identical candidate therefore carries no such incentive. The global compatibility test is unchanged. At inference neither head uses a target or an assignment loss.

The 128-design pilot reproduced both epochs of Graph loss and every final parameter. Flat and Adaptive trained from the common initialization over the same 10,000 examples in all 18 passes, with 109,440 panels and 301,662 sewn pairs per pass. The two heads used the same Joint image predictions and Separate requests at inference as [the archived Free and Graph controls](curve-assignment-results.md). The code reproduced the Free and Graph drawings and Graph grades before comparing them. All 500 inputs count for all four methods. There were no generation or relation rejections or solver failures. This study changes a coordinate head under a common planner and does not compare the two 8B generators.

| Head | Complete | Verified | Joint | T2 | Cutting failures | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 115 | 60 | 181 | 80 | .740994 | .769419 |
| Graph | 191 | 117 | 61 | 183 | 85 | .739515 | .772445 |
| Flat | 189 | 117 | 61 | 183 | 82 | .739115 | .767482 |
| Adaptive | 200 | 119 | 63 | 182 | 85 | .739706 | .774599 |

**Keep Free.** Adaptive passed six of the eight comparisons. Versus Free it lost .001288 IoU (paired 95% interval −.002296 to −.000297) and introduced 19 cutting failures while resolving 14. Its stitch F1 difference was +.005180 [−.003044, .013290]. Rejecting promotion follows the predeclared thresholds. The data informed prior development decisions.

## Which matches mattered?

Against Graph, Adaptive gained 14 complete matches and lost five, +1.8 percentage points [+.2, +3.6] by design and [+.20, +3.56] by 325 contour groups. Only three of the gains verified, and one of the losses had verified. This gives +.4 points [−.4, +1.2] by design. The [186 designs complete in both](../reports/orbit_overlap.csv) had identical verified and joint decisions. Adaptive gained two joint passes and lost none. It lost one T2 pass and gained none. Against Flat, Adaptive gained 13 complete matches and lost two. Verification gained four and lost two. Neither control comparison establishes a reliable whole-design advantage.

On the 111 training-unseen signed contours, Adaptive verified eight designs, compared with seven for each control. Each head had four joint successes in this subgroup. On the 34 new panel graphs defined in the original planner study, no head matched a single design completely. This group differs from the 42 training-unseen multigraphs in the later [supplied-plan experiment](witness-dimensions-results.md).

### Holding the transferred requests fixed

| Final geometry | Graph assignments | Adaptive assignments |
|---|---:|---:|
| Graph | 8,936 | 9,002 |
| Adaptive | 8,937 | 9,003 |

We [crossed](fixed-stitch-cross.md) verified archive inputs for every drawing. Entries count matched stitches meeting the transferred request after projection. Correspondence changed on 173 designs. On fixed Graph assignments Adaptive gained three stitches and lost two. On Adaptive assignments it gained five and lost four. The average geometry contribution was one additional passing stitch across 500 designs, with a paired interval of −.008 to +.012 per design. The remaining 66 arose from assignment changes. The interval for the total effect also includes zero. A gain in recovered stitches therefore gives weak evidence for better execution on unchanged stitch requirements.

[Counts](../reports/orbitcross_counts.csv) · [Intervals](../reports/orbitcross_intervals.csv) · [Transitions](../reports/orbitcross_changes.csv)

### Failure localization

We [partitioned newly complete drawings](orbit-obstacles.md) after seeing the main outcomes. Of 14 gains over Graph, ten satisfied their own requests but failed at least one directed reference requirement. All ten also failed complete instruction recovery. Three designs in the 14 had cutting problems, two overlapping with the ten and one after passing the directed residual check. Three verified, including two joint successes. Among the 186 shared complete designs, 67 failed on directed residuals for each head. For Adaptive 66 of those 67 still passed every self-declared requirement. [Disjoint and overlapping counts](../reports/orbitob_stages.csv).

### Replacing the instructions on the same closed drawing

The following [interventions](orbit-replay.md) use target declarations for diagnosis. The original 14 designs remain in every row. We kept the Adaptive drawing and reran projection with the original guards and budget. We repeated the independent evaluation, including rematching.

| Instructions replaced | Verified | Designs over tolerance | Seams over tolerance | Any cutting failure |
|---|---:|---:|---:|---:|
| None | 3 | 10 | 76 | 3 |
| Wrong type, complete replacement at that seam | 3 | 10 | 70 | 3 |
| Wrong side where type agrees | 3 | 10 | 76 | 3 |
| Amount where type and side agree | 4 | 9 | 41 | 3 |
| All | 5 | 8 | 34 | 3 |

None of the interventions lost an original verification. All 76 original directed failures coincided with a failed instruction check at that same address. Of those failures, 16 predicted equality for a gather and seven predicted a gather for ease. Four used the opposite donor and 49 used an incorrect gather multiplier. The amount intervention changed nine drawings. One recovered verification. Replacing all instructions recovered only two of the ten directed failures, below the six needed to prioritize prediction alone.

[Outcomes](../reports/replay_scores.csv) · [Address discrepancies](../reports/replay_types.csv) · [Design counts](../reports/replay_totals.csv)

### How much movement would correct instructions require?

Using the same closed drawing, [minimize the maximum allowed displacement](orbit-radius.md) subject to the hard 3 mm seam inequalities. The LP preserves the sewn edge shape family, allows unstitched straight edges to turn and retains the solver's restrictions on endpoints and curve motion. Numerical witnesses were reconstructed at a tolerance of 0.00001 mm. Cutting is checked separately.

| Requirements on the original 14 drawings | At most 10 mm | Within 10 mm and clean witness | Finite above 10 mm | LP infeasible |
|---|---:|---:|---:|---:|
| Emitted | 14 | 11 | 0 | 0 |
| Reference | 6 | 5 | 8 | 0 |
| Both at once | 4 | 3 | 8 | 2 |

All eight remaining directed failures exceeded the 10 mm limit under the reference requirements. Six required more than 20 mm and three more than 30 mm. In each of the eight, one or more individual requirements were out of reach even after dropping all other seam conditions. This held for 26 of 28 remaining gathers and four of six remaining ease requests. These constraints still include polygon closure and the permitted deformation family. The result does not rule out a different class of deformation or a different initial drawing.

[Minimum radius](../reports/oradius_counts.csv) · [Single-requirement checks](../reports/oradius_single.csv)

The current model already uses generated ratios when it closes panels. The substitution experiment changes the final projection only. The [timing intervention](#moving-the-same-request-upstream) below changes the same requests before closure.

## Reproduction

Follow the [training and rendering guide](../paper/reproduction.md#orbit-dependent-training-margins). The driver seals the 16 pilot drawings and grades before constructing the final set. Both drawing manifests are checked independently. The first pilot grading attempt required the full drawing file prematurely. It created no grades. The corrected reader reused the verified pilot drawings. The full evaluation reproduced those pilot cases.

```bash
nice -n19 "$py" -B scripts/verify_orbit_screen.py "$root" --first
nice -n19 "$py" -B scripts/verify_orbit_screen.py "$root" --published
nice -n19 "$py" -B scripts/fixed_stitch_cross.py "$root" orbit --published
nice -n19 "$py" -B scripts/orbit_obstacles.py "$root" --published
nice -n19 "$py" -B scripts/orbit_replay.py "$root" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/orbit_radius.py "$root" --published
```

On a fresh private study run the last four commands in order, first replacing `--published` with `--first` (use `--pilot` for orbit_obstacles), then omitting that switch for the full pass of the same script. Per-case geometry, solutions and witnesses stay on the research server. The full receipts start with `1fed4a21` for training, `91c9c671` for drawing, `2b12d669` for grading, `5ded2835` for the cross, `aafa7d89` for the failure split, `34fda54e` for request replay and `508d955a` for radii.

## Moving the same request upstream

We [changed the closure targets](orbit-early.md) before both balancing steps, preserving the original Adaptive model, proposed vectors, stitch graph and curve controls. Late is the All intervention above. Early gets the same transferred reference program at closure and projection. The first pilot encountered the legacy gather-only ratio interface. The corrected diagnostic projects proposed lengths inside the ease interval when needed, leaves admissible lengths unchanged and reproduces every original equality/gather prediction exactly. It keeps the same two-step closure and 10 mm **post-closure** projection limit.

| Original eight outside the projection budget | Length-feasible | Pass original addresses | Same correspondence | Verified and retained |
|---|---:|---:|---:|---:|
| Late | 0 | 0 | 8 | 0 |
| Early | 8 | 8 | 4 | 3 |

[Results by group](../reports/oearly_scores.csv). Four outputs lost complete correspondence. Of the four keeping the original correspondence, one failed cutting. Across all 14 cases verified and retained designs increased from five to eight without any loss. On the original eight, the largest change between corresponding closed vertices was 79.672 mm. All eight moved at least one vertex by more than 10 mm, including the three recovered designs, whose maximum was 34.451 mm. On the other six, the maximum was 8.695 mm.

This is a privileged test of timing. Its intervention changes the geometry presented to the solver. It does not give an inference-time predictor or a matched bound on total movement across all stages. The next question is whether the smaller movements sufficient for feasibility can preserve identity. Keep the independent complete correspondence check.

Use the same training inputs and drawing root. The pilot and full receipts begin with `f3a2a39f` and `32711288`. On fresh outputs use `--first` and then omit it before running the final check.

```bash
nice -n19 "$py" -B scripts/orbit_early.py "${inputs[@]}" "$paired" "$refs" --published
```
