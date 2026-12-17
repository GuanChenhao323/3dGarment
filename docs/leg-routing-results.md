# Releasing the inseam guide

We revisited the three selected [gain layouts](gain-assembly.md) with the
[registered guide](leg-routing.md). The two pants hems can pass to the wrong
side of the leg during closure. In the reference controls all six paths
enclosed their intended leg at initialization when closed virtually, and
none did at frame 10, before gravity. The auxiliary guide acts only during
these first 40 frames.

| Closed hems around the intended leg | Frame 40 | Frame 60 | Frame 239 |
|---|---:|---:|---:|
| Reference, original | 0/6 | 0/6 | 0/6 |
| Reference, guided | 6/6 | 4/6 | 0/6 |
| Generated, original | 0/18 | 0/18 | 0/18 |
| Generated, guided | 12/18 | 6/18 | 0/18 |

The [generated rows](../reports/leg_generated.csv) comprise Post, Separate
and Edit on each of three designs. The second design's inseam reached
812 mm in each arm, beyond the 800 mm guide cutoff. All six hems count as
failures, with blank trajectory fields. The other six generated trials and
all three [reference trials](../reports/leg_reference.csv) ended entirely
below the body with maximum seam gaps under 3 mm. Separate and Edit on
layout 3 ended with zero nonlocal intersections. At that instant even
their highest vertices were over ten metres below the origin.
Only the early closure effect survived inspection. The simulations
do not demonstrate wearable garments. The [waist comparison](waist-clearance.md)
tests a different obstruction.

## Reproduction

Use the same paths as [gain assembly](gain-assembly.md#reproduction).
Set B to a new server home output directory. Validation cases are fixed by
the original selection. Raw trajectories remain on the server.

```bash
set -e
args=("$PAIR" "$REF" "$H/draw" "$J/blind" "$H/grade" "$L/grade" "$Y/generated" "$Y/reference")
python -B scripts/route_inseams.py "${args[@]}" "$B/ref" --first
python -B scripts/route_inseams.py "${args[@]}" "$B/ref"
python -B scripts/route_inseams.py "${args[@]}" "$B/gen" --generated --first
python -B scripts/complete_leg_routing.py "${args[@]:2:5}" "$B/gen" "$B/complete"
python -B -m pytest -q -p no:cacheprovider tests/test_route_inseams.py tests/test_routing_tables.py
```

The original full generated runner raised an exception on the first
unrecognized inseam. The completion script reproduces the pilot, counts
each rejection explicitly and simulates the remaining valid cases. The
[table checks](../tests/test_routing_tables.py) also compare archived
contacts, maximum gaps and convergence against the preceding study.
