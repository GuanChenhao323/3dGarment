# Do the same seam rules survive export and meshing?

The [joint projection](protected-projection.md) accepts a seam residual of at most 3 mm. Its target for newly satisfied operations was 2.99 mm. A file can reproduce a compiled polyline accurately while the difference between its length and that of another polyline crosses the seam threshold. The direction of length loss matters. Shortening the receiver and shortening the donor can have opposite effects on a directed gather.

## Paired development check

We retain the original 500 generated inputs, including four failures. All three arms share the same 8,187 original matches. The independent declarations are fixed throughout scoring. We reloaded every archived drawing and required exact agreement on the indices of the original violations. No design is rescued by changing a match. The following values are counts of independently declared seams above 3 mm.

| Drawing | Original curves | Flattened | Metric DXF precision | 25 mm mesh | 10 mm mesh |
|---|---:|---:|---:|---:|---:|
| Raw | 5,862 | 5,864 | 5,867 | 5,865 | 5,865 |
| Joint equality | 1,529 | 1,557 | 1,701 | 1,657 | 1,610 |
| Joint median | 1,454 | 1,479 | 1,617 | 1,588 | 1,545 |

The [complete table](../reports/boundary_lengths_500.csv) distinguishes newly introduced and recovered failures. The compiler flattens curves with a 0.1 mm chord setting and uses a 3 mm minimum cutter spacing. For metric output each sew-line coordinate is formatted to two decimal places. We sum successive segments between the original edge starts, including the closing segment. For the simulation boundary we use the mesher's shared segment counts and sample at equal arc fractions. These full-cohort measurements use reconstructed sew lines and rest boundaries. They do not require running the physical simulation.

For joint median, 164 previously passing seams failed at DXF precision and one failure recovered. Of the 164, 162 originally had a residual of at least 2.98 mm. At the 25 mm mesh size, 135 passing seams failed and one recovered. The median amount beyond the limit among new failures was 0.002 mm at DXF precision and 0.141 mm on the coarse mesh. On 111 inputs with training-unseen topology, joint median still had more violations than joint equality in the original curve representation. We make no generalization claim.

We also checked whether the original 24-node quadrature caused these crossings. We recomputed Bézier arc lengths by [adaptive integration](../reports/boundary_quadrature_500.csv) with breakpoints at the roots of both derivative components. Maximum absolute changes in seam residuals were 0.016683 mm for raw, 0.020310 mm for equality and 0.027662 mm for median. Only one residual per arm changed by more than 0.01 mm. All 8,187 decisions per arm were unchanged.

### Actual files and meshes

We checked [the first eight inputs](../reports/boundary_actual_first_8.csv) and [all 60 designs verified by joint median](../reports/boundary_actual_verified_60.csv) in each arm. The latter is a conditional subset chosen by the outcome of one arm. It cannot estimate a population effect. We wrote DXF, read back the layer 14 sew-line polylines, checked point order, ran the 0.5 mm round-trip checks and an external ezdxf audit. We also triangulated the two meshes, checked their boundaries and measured the actual rest lengths. The compiler's edge offsets preserve correspondence for this audit. A DXF alone does not encode all directed rules. Files used only for round-trip checks were removed immediately.

Every measured length agreed with its reconstruction within 0.000001 mm and no threshold decision differed. On the first eight, mesh checks flagged two inputs per arm at each mesh spacing. All 180 exports and 360 meshes in the conditional subset passed the file or mesh checks. Among the 824 originally matched seams of those 60 median drawings, the independent length checks gave the following results.

| Representation | Newly failing seams | Affected designs | Worst excess above 3 mm |
|---|---:|---:|---:|
| Metric DXF | 20 | 16 | 0.005 mm |
| 25 mm mesh | 15 | 10 | 0.141 mm |
| 10 mm mesh | 4 | 4 | 0.017 mm |
| Union across formats | 33 | 23 | 0.141 mm |

Thus 37 of 60 designs kept all original passes in every representation. In the separate equality-verified subset, 30 of 43 did so. The [severity audit](../reports/boundary_severity_500.csv) counts an address once using its largest positive excess. Of the 23 affected median designs, only ten contained an excess above 0.01 mm and two above 0.1 mm. The original 3 mm rule remains fixed. Numerical crossings alone do not establish physical sewing failure. Across the full median cohort the worst excess was much larger, 4.329 mm. Some of the largest discrepancies involve short, strongly curved edges.

## Correction with a shared displacement budget

We tested a second projection after observing discretization losses on the development set. The solver has access to the generated input, previous projection and predicted operations only. Both methods use the same original 10 mm motion budget and closed-panel deformation family as the joint solver. They run only when an predicted operation that passes on curves fails at DXF precision or on a sampled boundary.

For each predicted pass keep the original curve constraint hard. Introduce one nonnegative slack per operation. Minimize the sum of the slacks and the existing small penalty for departure from the joint projection. Before the slack is added, the two methods use different targets.

- **Fixed** aims for 2.90 mm on the original curves.
- **Scaled** measures the ratio of each discrete length to its curve length at the starting solution. For a directed declaration with factor r, the estimated signed residual in format k is $s_{a,k} L_a/r - s_{b,k} L_b$. Bound its absolute value for every format using the same slack. The targets are 2.98 mm for DXF and 2.99 mm for curves and both mesh sizes.

The scaled coefficients can change after rounding, flattening or updating the number of mesh segments. We therefore regenerate the discrete boundaries. Revert if any prior predicted pass is lost in any of the four representations, a new cutting defect or degenerate edge appears, or no original downstream failure recovers. The hard protection concerns predicted operations. Independent scoring still counts losses at reference addresses. We recompute geometry metrics and rematch any changed design.

On [the first eight inputs](../reports/boundary_guard_8.csv), the number of joint median reference addresses failing at least one check was 35 before correction, 33 with a fixed target and 28 with scaled lengths. On the equality arm these counts were 38, 34 and 30. All four interventions retained the original 27 curve violations in each arm. For median, mean rematched stitch F1 fell from 0.5773 to 0.5546 with scaled lengths. One design accounted for that decline. None of these eight designs passed whole verification. This pilot motivates the larger comparison and cannot establish effectiveness.

## Editing and digital assembly

We kept all 17 designs in the verified median subset with a predicted gather. In pair order, request a 5% relative increase on the first predicted gather. The declared factor and the ratio measured from the drawing are two possible starting values. Both use the same local solver with at most 10 mm additional L1 motion per vertex. We score against the original independent directed factor multiplied by 1.05, retaining the other references and original correspondence. Every edited address matched an independent gather with factor 1.10.

In the [paired edits](../reports/boundary_edits_17.csv), zero unchanged drawings met the new target. Both edits attained it on curves for 16 of 17 inputs, and across all four representations for 15. All 51 exports passed the file audit. No other curve check was broken. Only seven designs per edited arm passed every independent check across formats. For edited designs the DXF was read back and mesh boundaries were reconstructed. These numbers do not include rematching. This cohort shows no advantage in pass counts for using a declaration over measuring the drawing.

We took the first and last of these 17 in the original order for [CPU assembly](../reports/boundary_assembly_2.csv) on a procedural body with cotton settings and 25 mm meshing. We assembled the drawings directly. We included the reference, raw generation, joint equality, joint median and both edits. All 12 runs reached 240 frames. None converged. Even the reference garments ended with 598 and 1,135 nonlocal intersections, and the first fell below the body. The two edits had identical recorded assembly metrics on each input. Thirteen designs overlap the previous set of 18, including both simulated ones. The two reference rows reproduce the [previous controls](../reports/image_edit_assembly_2.csv). These are repeated measurements. They cannot establish a benefit in drape or physical sewability.

## Reproduction

Finish the [original projection and grading](protected-projection.md) first. Keep its private output and reference paths. Use the project Python environment and Bash at the repository root. Run the first eight before expanding the audit. All downstream corrections operate without the reference directories. Those paths enter the grading and evaluation scripts.

```bash
set -e
export PYTHONPATH="$PWD/scripts:$PWD:$HOME/GarmentCode" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d="$OUT/anonymous/full"
r="$d/readout"
u="$r/distribution"
j="$u/protected"
b="$j/boundaries"
inputs=("$d/plain_pred" "$r/pred" "$d/plain_score" "$r/free" "$u/pred" "$j/solve" "$j/grade")
cpu=$(python -B -c 'import os; print(min(os.sched_getaffinity(0)))')
py=(nice -n19 taskset -c "$cpu" python -B)
for flag in --first ""; do
  "${py[@]}" scripts/audit_boundary_lengths.py "${inputs[@]}" "$b/lengths" $flag
  "${py[@]}" scripts/verify_boundary_lengths.py "${inputs[@]}" "$b/files" $flag
  "${py[@]}" scripts/solve_boundary_guard.py "$d/plain_pred" "$r/pred" "$u/pred" "$j/solve" "$b/guard" $flag
  "${py[@]}" scripts/score_boundary_guard.py "$PAIR" "$REF" "${inputs[@]}" "$b/lengths" "$b/guard" "$b/score" $flag
done
"${py[@]}" scripts/audit_boundary_severity.py "$b/lengths" "$b/files" "$b/severity"
for flag in --first ""; do
  "${py[@]}" scripts/check_boundary_quadrature.py "${inputs[@]}" "$b/lengths" "$b/quadrature" $flag
done
for mode in edits pilot assembly; do
  "${py[@]}" scripts/trace_boundary_edits.py "$PAIR" "$REF" "${inputs[@]}" "$b/files" "$b/edits" "$mode"
done
```
