# Why a closed seam can still give a failed assembly

We followed the [leg routing experiment](leg-routing-results.md) through
three comparisons. The two reference patterns are trousers with and
without a separate waistband. They are selected examples. Different meshes
can produce different triangle counts. No result here estimates population
success or establishes fit.

## Waist size and support

The [perimeter bound](waist-clearance.md) accounts for all direct seam
bridges, including darts. With 3 mm per bridge, resting waistlines of
843 and 844 mm would need at least 20.925% and 18.649% total extension,
respectively, to enclose the procedural torso while staying in the given
band. The convex hulls of the mean avatar's central horizontal sections
measured 845.908 and 847.562 mm at the corresponding initial heights.
See the [measured lengths](../reports/waist_bounds.csv).

Across both avatars, with the temporary guide and no waist support,
both trousers fell. With continuous vertical support, both legs remained
threaded in every case. Here are the supported results at frame 239.

| Layout | Body | Max gap (mm) | Nonadjacent pairs | Absolute strain P95 | Reached static |
|---|---|---:|---:|---:|---|
| 1 | Capsule | 10.413 | 74 | 29.44% | Yes |
| 1 | Mean | 11.267 | 10 | 25.35% | No |
| 2 | Capsule | 0.650 | 62 | 20.41% | Yes |
| 2 | Mean | 0.585 | 0 | 13.72% | Yes |

[Frame checks](../reports/waist_support.csv) use a pair of common interior
lines verified on both bodies. The static flag means the solver met its
low-motion condition at least once. It does not assert zero final motion.
The [location check](../reports/waist_residuals.csv) found 20 excessive
sewn point gaps on layout 1 with either body at frame 239. None directly
touched the free waist. All residual nonadjacent intersections involved
triangles whose vertices started below the 960 mm band. This spatial split
does not rule out force transmission between regions.

## Transferring the successful reference condition

Only layout 2 met all the registered final checks. The original guide
detector rejected all three generated drawings in this layout. The new
[hem bridge rule](hem-bridge-transfer.md) exactly recovered the nine
previously accepted guide selections and supplied guides for the three
rejections. We preserved the original failures and used the latter three
for this follow-up. All four drawings retained two closed, correctly
threaded hems at the final frame. No terminal cloth vertex was inside the
body. Direct cloth versus avatar intersection testing found 15, 43 and 33
intersecting triangle pairs on Post, Separate and Edit. The reference
had 28 at frame 40, 12 at frame 60 and zero at frame 239.
The largest vertex displacement from frame 230 to 239 was 0.909 mm on
the reference. See [actual frame measurements](../reports/hem_transfer.csv).

## Changing the fixture alone

Each generated drawing had five pairs of sewn points separated by more than
3 mm. All five touched the waist support. The two endpoints can have
different initial heights. [Sharing the support level](shared-waist.md)
within each virtually sewn node preserves the average across the supported
vertices. The largest changes in the lower bounds were 20.020, 9.999 and
9.999 mm. This fixture acts in 3D and does not spend the generator's 2D
coordinate budget. The flat reference was unchanged and reused.

![Maximum gap, self-crossings and cloth versus body pairs for both fixtures](../paper/hem_transfer.svg)

Under shared support, all three maximum gaps were below 3 mm. Crossings
remained on all three, including 20, 24 and 16 nonadjacent pairs.
A smaller gap in this example is sensitive to support choices even when
the underlying drawing is held fixed. We keep the original 2D verdicts,
the original unsupported trajectories and the [paired diagnostic](../reports/shared_waist.csv)
separate. There is no basis here for ranking generators by final seam gap.
Further assembly work should test collision handling with the support
rule held fixed across methods.

## Reproduction

Use the [routing commands](leg-routing-results.md#reproduction) to set
args and B, and set AVATAR to the original GarmentCode assets/bodies/mean_all.obj.
Each stage seals its own inputs. Only small aggregate tables are published.

```bash
set -e
both() {
  python -B "$@" --first
  python -B "$@"
}
short=("${args[@]:0:3}" "${args[@]:6:2}" "$B/ref")
both scripts/waist_clearance.py "${short[@]}" "$AVATAR" "$B/waist"
both scripts/waist_residuals.py "${short[@]}" "$B/waist" "$B/residuals"
base=("${args[@]}" "$B/ref" "$B/waist" "$AVATAR")
both scripts/hem_bridge_transfer.py "${base[@]}" "$B/transfer"
both scripts/shared_waist.py "${base[@]}" "$B/transfer" "$B/shared"
python -B scripts/plot_hem_transfer.py
python -B -m pytest -q -p no:cacheprovider tests/test_{routing_tables,waist_clearance,hem_bridge_transfer,shared_waist}.py
```
