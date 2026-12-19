# When two solutions to the same sewing problem disagree

**None of the fourteen trajectories both converged and ended without nonlocal cloth intersections.** In four of seven paired designs the entire garment fell below the body under both policies. The smaller seam gaps in some of these trials cannot be interpreted as successful dressing.

[Assembly protocol](discordant-assembly.md) · [Simulation counts](../reports/discordant_assembly.csv) · [All paired changes](../reports/discordant_differences.csv) · [Trajectory checks](../scripts/discordant_assembly.py)

## Exactly which designs?

The [Program generator](paired8-transfer-results.md) produced its own free outlines, stitch partners, placement and commands from a single image. We compare executing the emitted operations with executing a training-set lookup (Procedure) on the identical starting drawing and pairing. Both have the original 10 mm movement budget. Five of 500 development designs passed independent verification only with Emitted, two only with Procedure. The same seven disagreements remained after DXF and mesh conversion. They include a previously published illustration. We kept that pair's trajectories, simulated the six additional pairs and report them separately. We fixed the population and both comparison directions before running those six pairs.

This conditional comparison has two distinct questions. Does the **version that passed the 2D check** have fewer intersections? Does **Emitted** differ from Procedure? In two of the seven designs Procedure passed. The two comparisons must therefore be distinguished.

We used the original predicted placement and independently triangulated rest patterns at a nominal 25 mm spacing. Each CPU Warp trial used cotton, the same procedural body and 240 frames without early stopping. All completed. The evaluator reconstructed rest points, triangles, panel identities and initial positions, checked the position archive against the saved final state, counted intersections excluding triangle pairs sharing a virtually sewn vertex, and recomputed the mean and maximum seam gap and the 95th percentile of absolute edge strain. The reference labels never entered XPBD.

## What changed downstream?

![Direction of paired final-state changes by verification status](../paper/discordant_assembly.svg)

| At frame 239, passing versus failing projection | Lower | Tied | Higher | Median paired change |
|---|---:|---:|---:|---:|
| Nonlocal intersecting triangle pairs | 2 | 3 | 2 | 0 |
| Vertices inside body | 0 | 6 | 1 | 0 |
| Mean seam gap | 1 | 0 | 6 | +0.020 mm |
| Maximum seam gap | 2 | 0 | 5 | +0.017 mm |
| 95th percentile absolute edge strain | 5 | 0 | 2 | −0.0589 percentage points |

Only the previous pair met the simulator's convergence criterion, with three intersecting triangle pairs for Emitted and 21 for Procedure. **In the other six designs a 2D pass coincided with fewer intersections once, a tie three times and more intersections twice.** There were two zero-intersection outcomes in each verification condition. The intersection count depends on triangulation. The median of within-design differences need not equal the difference between the medians.

## Why final gaps can mislead

The [height audit](assembly-height.md) followed inspection of the large downward motion. At initialization and frame 40 no connected sewn component was entirely below the lowest point of the capsule body (35 mm on the vertical axis). By the final frame, **every vertex** was below that point in both versions of four designs. No design had a mixture of fully fallen and remaining components. The other three are unclassified with respect to wearability. The mean vertical drops across vertices had medians of 9.483 m for the passing projections and 9.885 m for their counterparts. [Component counts](../reports/assembly_height.csv) · [Failure cross-tabulation](../reports/assembly_failures.csv).

In the seven failing projections, two failed T2 alone, two exceeded the independent 3 mm directed threshold alone, and three failed both checks. None failed cutting or changed stitch correspondence. The five designs above 3 mm contained nine offending stitches. We compared the same edge pairs across versions in a [secondary analysis](discordant-seams.md). The per-design mean directed error at these stitches fell from a median 8.468 mm to 2.081 mm. This reduction follows from selection by verification. The final mean spatial gaps at the same addresses were lower on two designs, tied to the nearest micrometre on one and higher on two. A failing address had the largest mean gap of its garment on only one design. Four of the five designs had fallen entirely below the body. [Address-level summaries](../reports/discordant_seams.csv).

A directed error measures whether the two cut lengths support a requested operation, including deliberate gathering. A gap measures the spatial separation of sampled points after the simulation pulled them together. On these failed assemblies the latter gives little indication of which seam missed the former.

## Exploratory strain observation

Across all seven designs **Emitted** had a lower final 95th percentile of absolute mesh-edge strain than Procedure, including the two where it failed independent 2D verification. The median paired difference was −0.4102 percentage points. We noticed the sign pattern after comparing multiple diagnostics and [traced all 25 stored frames](discordant-strain.md).

| Saved frame | Emitted lower / 7 | Median paired difference, percentage points | Both fully below body |
|---|---:|---:|---:|
| 20 | 3 | +0.0668 | 0 |
| 40, sewing ramp boundary | 6 | −0.5708 | 0 |
| 60, gravity ramp boundary | 5 | −0.2356 | 0 |
| 130 | 7 | −0.3307 | 4 |
| 239 | 7 | −0.4102 | 4 |

For each design we took the median paired difference over frames 0–40. Five of seven favored Emitted. Over frames 60–239 six did. Frame 130 was the first saved frame where all seven favored Emitted. Treating the frames as independent trials would overstate the evidence. Different triangulations, the selected cohort and the four complete falls preclude a claim of improved drape. [Full time course](../reports/strain_frames.csv) · [Within-design windows](../reports/strain_windows.csv).

## Do the source patterns also fall?

We [ran the corresponding reference drawings](discordant-references.md) with their own geometry, placement metadata and stitches in the same CPU setup. We reused the previous reference and ran all six others. All seven completed 240 frames. No component was wholly below the body at frame 40. **The same four source garments fell entirely below the body by frame 239.** None had a partial loss. The only converged source was the old example, which had 13 final nonlocal intersections. One source had no final nonlocal intersections, but did not converge. [Reference results](../reports/discordant_references.csv) · [Code](../scripts/discordant_references.py).

**Decision.** The single illustration cannot support a claim of collision reduction. The four common falls can occur without a generative error. In [follow-up source controls](assembly-support-results.md), temporary waist support prevented one complete fall. Substituting a neutral body changed which designs fell and left the count at four. Neither change established stable draping across these designs. All runs use serialized source geometry in our assembly pipeline. They do not reproduce the original dataset simulation.

## Reproduction

Use the original [8B development and transfer archives](paired8-transfer-results.md#reproduction) and the project environment on the server. The first run of the assembly script processes a previously unassembled pair. Full execution reuses that pilot and the archived parent and procedure trajectories. Later scripts use the first new pair as their pilot. For an existing installation keep the sealed simulations and invoke each script only with `--published`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
py="$HOME/venvs/sewable/bin/python"
q="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$q/validation_0bdd7f0f"
addr="$q/address_65cde9b2/canonical_fd036c34"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
for script in discordant_assembly discordant_seams audit_assembly_height trace_discordant_strain discordant_references; do
    cmd=(nice -n19 "$py" -B "scripts/$script.py" "$val" "$addr" "$refs" "$star")
    "${cmd[@]}" --first
    "${cmd[@]}"
done
```

The [daily record](../reports/daily/2026-12-20.md) pins the experiment receipts. Per-case archives remain private. The [figure](../scripts/plot_discordant_assembly.py) uses only aggregate counts.
