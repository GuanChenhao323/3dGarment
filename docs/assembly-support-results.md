# What kept the garment on the mannequin?

The [first paired assembly experiment](discordant-assembly-results.md) found that the same four of seven garments fell completely below the mannequin with either generated projection and with the source pattern. We examined all seven designs, including those that stayed within the body's vertical extent. These were selected because the two generated projections disagreed under independent 2D verification. They cannot estimate a population rate.

## Locating the opening

We identified the initial highest free boundary after joining stitch endpoints, then tracked the same material vertices throughout each trajectory. A virtual loop uses the mean position at each shared node. We call it **retained** when its mean height is at least 940 mm and its horizontal projection winds around the mannequin's vertical axis. The threshold is the original hip landmark and is identical in every comparison. This check can pass despite penetration, severe stretching, self-intersection or continuing motion.

The [opening audit](assembly-openings.md) found no ambiguous boundary graphs among the 21 original runs. Every initial opening lay between hip and waist by mean height. No cloth reached the shoulder landmark. The final recorded zero-gravity frame was 30. At that frame all openings wound around the central axis under virtual closure, but the seams still had large gaps. At frame 40, the first frame with gravity, all 21 still wound around the axis. At frame 239 only one design per arm passed the retention check. Four were entirely below the body and two more had slipped below the hip by mean opening height. Winding alone could still hold after a fall. [Trajectory summary](../reports/assembly_openings.csv).

## What temporary support changed

[GarmentCodeData](https://ls7-gv.cs.tu-dortmund.de/publications/2024-garment.pdf#page=10) uses labeled attachment constraints early in assembly. We tested a [simplified version](released-waist.md) on the seven source patterns. A vertical lower bound on the top opening rose to 1100 mm over ten frames. We removed it after frame 59 and allowed free motion for 180 frames. No horizontal positions were prescribed.

At frame 60, all seven openings met the retention check compared with three without support. At frame 239 the counts were two versus one, with one gain and no losses. Complete falls decreased from four to three. One design converged under each schedule. The median across designs of the 95th percentile absolute edge strain rose from 2.38% to 22.68%. The original drapes included garments lying entirely outside the body, making low strain hard to interpret. The net gain of one missed the specified minimum of two. We did not extend attachment to the generated arms. [Support outcomes](../reports/released_waist.csv) · [Paired changes](../reports/waist_pairs.csv).

## A length requirement imposed by the body

Within the common vertical interval of the mannequin's two torso cylinders (960–1350 mm), a closed opening encircling the axis without penetrating either cylinder needs at least **1025.4 mm** of material in its deformed state. This follows from the perimeter of their projected convex hull. See the [derivation and assumptions](waist-fit.md). The condition ceases to apply once the garment slips below the interval.

All seven source openings fell short at rest. Their median cut length was 844.96 mm, requiring a median 21.36% extension for such a fit. Both generated projections had median cut length 843 mm. At frame 60, all seven temporarily supported source openings were still inside this height interval, wound around the axis and cleared both cylinder interiors under virtual closure. Their median material extension was 22.62%, measured along the real segments, excluding stitch gaps. This local length change differs from strain across the entire mesh. [Length and clearance checks](../reports/waist_fit.csv).

## Changing the body without attaching the cloth

The [neutral body comparison](neutral-assembly.md) uses the same seven designs. We substituted the existing GarmentCode neutral mesh in the straight stance, whose measurement file gives a waist circumference of 843.338 mm. The body mesh uses metres and the measurement file uses centimetres. We verified the object's 1719.9 mm height and floor position and used the original world coordinates. Each initial cloth mesh, its panel indices, its rest coordinates and its placement matched its original archive exactly. The mesh collider uses a 15 mm signed distance grid. The change includes body shape, pose, dimensions and collision representation. We did not choose a different leg pose for trousers.

![Three attachment and collider settings evaluated on seven source patterns](../paper/assembly_support.svg)

At frame 60, three designs reached the common 940 mm threshold and all seven reached the neutral body's own measured hip level (852.9 mm). By frame 239, **none** met either retention criterion. Four fell entirely below the body by both lower bounds. Three of the original four fell again, one original fall disappeared and one new design fell. No run converged. All seven had nonadjacent triangle intersections at the final frame, with a median of 704 intersecting pairs. The grid reported no interior vertices at that point. A garment that has fallen away can produce that reading. [Neutral body results](../reports/neutral_assembly.csv) · [Paired whole losses](../reports/body_pairs.csv).

**Decision.** Neither intervention justified further runs on the generated projections under the predeclared rules. Body dimensions constrain opening length, yet a closer nominal waist circumference alone did not produce stable assembly in this pipeline. Both the failure on source drawings and the disagreement between early and late behavior limit what a final seam gap can establish. Retain the original 2D comparison and these failed 3D controls. A future physical comparison needs evidence of stable contact, convergence and freedom from nonlocal intersections on source drawings first. We have not tested the combination of support with a different body and do not know if it would help.

## Reproduction

Follow the [assembly setup](discordant-assembly-results.md#reproduction) through the source controls. Use the same pinned study root, project environment, CPU and serialized inputs. Leave the GarmentCode checkout and its existing body files in place at `$HOME/GarmentCode`. File digests for the body and the saved trajectories are checked before use. The opening and length diagnostics read saved states. The two interventions each start from the original placements.

```bash
for name in audit_assembly_openings released_waist waist_fit neutral_assembly; do
    cmd=(nice -n19 "$py" -B "scripts/$name.py" "$val" "$addr" "$refs" "$star")
    "${cmd[@]}" --first
    "${cmd[@]}"
done
```

For an existing completed study run each command once with `--published`, omitting the pilot flag. This checks the saved trajectories and public aggregates without rerunning the dynamics. Run `nice -n19 "$py" -B scripts/check_body_pairs.py "$star"` to verify the final paired losses against both sealed runs. The [daily record](../reports/daily/2026-12-20.md) includes the receipt prefixes. Regenerate the [figure](../paper/assembly_support.svg) with `python -B scripts/plot_assembly_support.py` using the public tables.
