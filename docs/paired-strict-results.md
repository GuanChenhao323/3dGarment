# A fairer test of the direct sewing program

**The program did not meet the prespecified criteria at either movement limit.** With 40 mm available it gained four clean designs over the geometry generator with a training lookup. Its lower panel IoU and stitch F1 exceeded both tolerances. With 10 mm available the clean counts were equal. Neither generator delivered a clean design in the unseen contour or novel graph strata.

![Paired effects and uncertainty on development designs](../paper/paired_drawing.svg)

## What each system received

Each [8B adapter](paired-validation.md#paired-image-inference) generated its own free contours and stitches from the same image and prompt. The [frozen development comparison](paired-strict-drawing.md) uses all 500 ranks, with 26 Geometry and 32 Program rejections. Procedure retrieves program declarations by generated address from the training set. This control uses procedural supervision. The measured lookup instead derives its labels from training geometry. Emitted reads the Program adapter's own declarations. Each source controls both construction and acceptance. The independent evaluator alone reads reference declarations.

The original remains if it already passes cutting and every proposed instruction, or if its replacement does not pass both. Curved segments preserve shape up to similarity. The smaller limit contracts the proposed vertex motion uniformly per panel and repeats the checks. Both are development interventions. Neither changes the reserved solver. Three Geometry constructions failed under each policy at each cap, two on winding or collapse and one on zero length. They retain the original. No Program construction failed.

## Paired comparisons

Fixed T2 checks the original reference assignment and falls back to equality on unmatched generated stitches. It requires at least one match and all generated stitches evaluated. Strict adds complete initial correspondence. Clean requires a complete freshly computed match, all directed residuals within 3 mm, T2 on that assignment and no cutting failure. Joint adds recovery and satisfaction of all the method's instructions. Rejections earn zero. The limits apply to L1 movement of each vertex in millimetres.

| Generator and rule | Limit | Switches | Fixed T2 | Strict | Clean | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry raw | 0 | 0 | 80 | 64 | 59 | — | 15 | .68215 | .63430 |
| Program raw | 0 | 0 | 83 | 61 | 58 | — | 11 | .67392 | .61730 |
| Geometry Procedure | 40 | 171 | 117 | 85 | 78 | 67 | 15 | .68006 | .62708 |
| Program Emitted | 40 | 153 | 129 | 85 | 82 | 68 | 10 | .67122 | .61485 |
| Geometry Procedure | 10 | 94 | 113 | 84 | 78 | 67 | 15 | .68103 | .63357 |
| Program Emitted | 10 | 75 | 116 | 81 | 78 | 65 | 11 | .67335 | .61794 |

At 40 mm, Program gained 29 fixed T2 passes and lost 17 relative to Geometry Procedure. The difference was +2.4 percentage points (95% interval −0.19 to +5.05). It gained 16 clean designs and lost 12, a difference of +0.8 points (−1.46 to +3.04). At 10 mm the fixed T2 difference was +0.6 points (−1.88 to +3.11), with 14 clean gains and 14 losses (−2.14 to +2.12). These descriptive intervals resample 325 exact reference contour topologies in pairs, 10,000 times with seed 1212. They do not include training randomness.

At the larger cap the raw IoU deficit of .00823 grew to .00884. The raw F1 deficit of .01700 narrowed to .01222. The threshold was .005 for each. On the original matches Program repaired 267 previously failing seams and harmed 66, versus 232 and 34 for Geometry Procedure. Of 14,266 reference stitches, the returned drawings matched 7,587 and 7,708 respectively. Their 3 mm hit counts were 6,505 and 6,525. Ten Geometry and eleven Program outputs had no match, separate from rejected generations.

Reducing the limit eliminated 78 Program replacements. All four lost clean designs failed to satisfy their own instructions after contraction. Geometry lost 77 replacements with no change in the set of clean designs. With the larger limit 84 Program and 90 Geometry results exceeded 10 mm. [All 26 rows](../reports/paired_drawing_scores.csv), [paired effects](../reports/paired_drawing_effects.csv), [transitions](../reports/paired_drawing_transfer.csv), [movement](../reports/paired_drawing_limits.csv) and [decision](../reports/paired_drawing_gate.csv) retain every control.

## Why the ranking changes

At 40 mm, Geometry with equality alone had 148 fixed T2 passes, 70 clean and 34 joint. With the measured lookup these counts became 93, 68 and 51. Enforcing equality also helps the checker's fallback on unmatched joins. This can raise T2 even when the recovered graph and instructions are wrong.

The [earlier counterexample](strict-direct-results.md) transfers. Keep the predicted ease permission, but draw equality at those stitches, retaining all gather ratios. Clean success rises from 82 to 85 for Program and from 78 to 90 for Geometry Procedure. Joint counts stay at 68 and 67. At 10 mm the same intervention yields 79 and 86 clean designs with 65 and 67 joint. The larger clean gain observed for the lookup reverses the order at 40 mm. The upper limit of a one-sided constraint is not a reliable target.

### What came from initial pairing?

These retrospective [strata](../reports/paired_drawing_strata.csv) compare both methods on exactly the same images. Neither model can observe the partition during generation.

| Initial full match | Designs | Geometry fixed T2 | Program fixed T2 | Geometry clean | Program clean | Geometry joint | Program joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both | 113 | 74 | 78 | 68 | 74 | 59 | 62 |
| Geometry only | 28 | 11 | 5 | 10 | 0 | 8 | 0 |
| Program only | 13 | 2 | 7 | 0 | 7 | 0 | 5 |
| Neither | 346 | 30 | 39 | 0 | 1 | 0 | 1 |

With 40 mm available both generators achieved **85 fixed T2 passes with complete initial matching**. The other 32 Geometry and 44 Program passes came from incomplete assignments. On the common 113, Program gained a net six clean designs. The remaining 387 reduced that margin to four. Requiring the full signed reference contour topology in addition to clean success leaves exactly 58 in each arm. The corresponding joint counts are 51 Geometry and 50 Program.

We joined the prior [structural audit](cross-generator-results.md) by rank and both drawing and score digests. The two training geometry files have identical SHA-256 digests. On 111 target signed contours absent from training, Geometry and Program reached five and six fixed T2 passes at 40 mm, but **zero complete matches**. Neither recovered a complete match on 42 unseen panel multigraphs either. These strata can overlap. Training novelty does not certify that a design lies outside a component library.

## Transfer to DXF and rest meshes

Every clean output in the [eight registered conversion rows](paired-strict-transfer.md) retained its reference checks through both DXF round-trip and the 25 mm rest mesh. No joint success was lost. These 656 arm-by-design results include repeated designs and identical shapes. See the [conversion checks](../reports/paired_drawing_conversion.csv) and [paired changes](../reports/paired_drawing_conversion_pairs.csv).

## The same designs under XPBD

Fifteen designs across eight distinct topologies were new clean gains for both generators at 40 mm and retained both conversions. We used the [first three distinct topologies](paired-strict-assembly.md) and simulated each generator before and after selection. Every trial used the same procedural mannequin, generated placement, 25 mm sampling, cotton preset and CPU Warp settings for 240 frames. The preset is a numerical model. No physical trial took place.

| Design | Generator | Maximum gap, mm | 95th percentile strain | Nonlocal triangle intersections at frame 239 |
|---|---|---:|---:|---:|
| 1 | Geometry | 0.001 → 1.328 | 0.88% → 0.89% | 0 → 17 |
| 1 | Program | 0.020 → 0.001 | 0.84% → 0.48% | 19 → 6 |
| 2 | Geometry | 11.084 → 11.437 | 34.90% → 35.59% | 5 → 13 |
| 2 | Program | 9.856 → 11.115 | 34.70% → 35.02% | 5 → 0 |
| 3 | Geometry | 0.807 → 0.670 | 33.26% → 32.79% | 0 → 0 |
| 3 | Program | 0.795 → 0.697 | 33.22% → 32.97% | 0 → 0 |

Design 1 fell off the body in all four trials. This led to an additional diagnostic on the three corresponding reference patterns using the same simulation settings. The top of the first reference fell below the lowest vertex of the mannequin display mesh by recorded frame 90, versus frame 80 for all four generated drawings. Mean vertical drop reached 12.59 m for that reference and 13.00–13.20 m for the generated drawings. None of these five converged. The small seam gaps on this case are misleading. This test cannot separate body mismatch, missing support, placement and other simulator effects.

All ten trajectories for designs 2 and 3 converged. The two generators both increased maximum gap and strain on design 2 and both reduced them on design 3. Mesh sampling changes with the outline. These three conditional examples cannot establish a general drape benefit. [Eligibility](../reports/paired_drawing_eligibility.csv), [generated trajectories](../reports/paired_drawing_assembly.csv), [reference controls](../reports/paired_drawing_reference.csv) and [support checks](../reports/paired_drawing_support.csv) report derived measurements only.

## Research decision

The independent generator comparison fails the fidelity gate and exposes a structural limit on novel targets. A graph that never proposes the needed panels and edges gives a length solver no addresses to constrain. The next generator experiment must test whether planning the graph separately improves both coverage and end-to-end clean success. [SewFusion](https://arxiv.org/html/2609.23548v1) separates discrete topology generation from panel geometry. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/html/2607.21213v1) predicts panel connectivity and fine seam correspondences on supplied pieces. These motivate separating errors in graph generation from errors in drawing a given graph. Neither supplied panel geometry nor an oracle topology may be counted as autonomous generation.

## Reproduction

Use the existing private validation, address and lookup archives from the [paired study](paired8-results.md) and the completed [previous Direct study](strict-direct-results.md). The additional cross-generator folder is the existing [coverage archive](cross-generator-results.md#replay). Run in the project root with the established single-thread CPU environment. The commands below reconstruct the analyses on a server holding the private inputs. Git contains aggregate measurements only. See the [daily log](../reports/daily/2026-12-18.md) for the exact archive hashes. Run each published check after its full stage.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
py="$HOME/venvs/sewable/bin/python"
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
a="$z/address_65cde9b2/canonical_fd036c34"
draw="$a/inputs/generated"
lookup="$a/grade/generated"
root="$z/peers_2e1b8066"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
cross="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c/cross_generator"
common=("$val" "$refs" "$draw" "$lookup" "$root")
run_stage() { nice -n19 "$py" -B "scripts/$1.py" "${@:2}"; }
run_pair() { run_stage "$@" --first && run_stage "$@"; }
run_pair draw_paired_strict "$val" "$draw" "$root"
run_pair grade_paired_strict "${common[@]}"
run_stage summarize_paired_strict "$root"
run_stage summarize_paired_strict "$root" --published
run_pair trace_paired_drawing "$root" "$cross"
run_stage trace_paired_drawing "$root" "$cross" --published
run_stage transfer_paired_strict "${common[@]}" --first
run_stage transfer_paired_strict "${common[@]}" --extra
run_stage transfer_paired_strict "${common[@]}"
run_stage transfer_paired_strict "${common[@]}" --published
run_pair assemble_paired_strict "$val" "$root"
run_stage assemble_paired_strict "$val" "$root" --published
run_pair reference_paired_drawing "${common[@]}"
run_stage reference_paired_drawing "${common[@]}" --published
"$py" -B scripts/plot_paired_drawing.py
```

The first two stages and the topology audit require the initial eight decisions to replay before scoring all 500. For conversion the first eight had no clean result in the selected policies. The first eligible rank supplied five outputs and was independently replayed. Assembly uses the first Geometry pair as a pilot and the reference follow-up uses the first reference. The simulation scripts reuse sealed trajectories and independently reproduce their measurements. From a clean archive, stages whose outputs are pinned by later stages must match the original receipts before the next stage. A new simulation may need its own receipt if the compressed archive bytes differ.
