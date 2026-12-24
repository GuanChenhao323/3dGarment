# Correct pairing and correct seam location are different tests

[Plan](vector-seam-location.md) · [Counts](../reports/vector_location_counts.csv) · [Paired outcomes](../reports/vector_location_pairs.csv) · [First failures](../reports/vector_location_stages.csv)

On 500 development images, Vector produced 301 drawings with a signed graph isomorphic to the target. The diagnostic used both graphs during scoring. It chose a correspondence by shape alone among those preserving the next sewn edge, partner and flip. All 301 selected maps were stable after projection. An exhaustive search using the reference commands found no additional drawing with compatible commands and lengths.

| Source | Signed graph | Right types and donors | All commands | Reference lengths | Both on any one map | Stable Joint before location test |
|---|---:|---:|---:|---:|---:|---:|
| All 500 |301|190|113|144|113|109|
| Unfamiliar contours, 111 |29|5|3|4|3|3|
| New panel graphs, 42 |4|0|0|0|0|0|
| Still missing after free-run matching, 100 |100|39|14|17|14|12|

In the last row, 86 missed an instruction and two more failed cutting. The 12 remaining drawings all passed the directed reference length test and their own requests. They all had at least one ordered endpoint more than 20 mm away from its counterpart after centering panels, at entry or exit. This observation alone cannot establish that their errors are larger than usual.

| Scoring map | Signed Joint | Also within 5 mm | 10 mm | 20 mm |
|---|---:|---:|---:|---:|
| Original |87|0|1|10|
| Whole free intervals |97|0|1|10|
| Signed graph with geometric costs |109|0|1|10|

The maximum-distance filter applies to every sewn endpoint at both stages. In the paired file, gain and loss compare the candidate at that threshold with the original **unfiltered** control, while control_local applies the same threshold to the control. The 22 additional successes without that filter depend on reference topology during evaluation. No improved generation is claimed. The [next check](vector-location-scale.md) measures the contribution of overall scale and replays the limits by a second enumeration.

Run `python -B -m experiments.structure.vector_seam_location ROOT PAIRED REFS` with the [Vector inputs](vector-intervals-results.md). Use `--published` for verification. Code ce39c49a, first eight `db5a32e4ac0cf4a7c4acb2e865fc1093e5dd28f38c3439ecab141640adac5812`, full `8ea74b129094944cd15c168f96ccf2aee33d178e2812f81d3b031eeca2484bc3`.
