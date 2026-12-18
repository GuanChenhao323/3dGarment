# Can a different set of links rescue a generated contour?

[Protocol](paired-stitch-reach.md) · [Study of length intervals and cyclic assignments](contour-domains.md) · [Independent replay](../scripts/paired_stitch_reach.py)

We recovered the full archives for the earlier eight-image pilot. The 500 development images include the original eight. Each 8B adapter generated its own panels, edge counts, curve controls and stitches. This diagnostic replaces the links and supplies the correct flip and drafting requests. It measures a potential route to repair. The original [generation scores](paired8-results.md) are unchanged.

![Partition of initially incomplete drawings and verification by edit](../paper/stitch_reach.svg)

## What the generated contours can accommodate

We map target panels and edges to the original generated geometry using the frozen independent evaluator. An incomplete drawing is addressable if every target seam endpoint has a distinct match. This permits deleting, adding and swapping links. It prohibits inserting panels and splitting or merging edges. Among the addressable drawings we test the reachable lengths of both edges of each required seam. The vertex budget is 10 mm L1. Arc endpoints and world-space Bézier controls stay fixed. The relaxed length intervals allow inconsistent choices of the same vertex on incident edges. Failure of a single seam even with this freedom excludes the fixed assignment under these conditions.

| Stage | Geometry | Program | Geometry on unseen | Program on unseen |
|---|---:|---:|---:|---:|
| Images | 500 | 500 | 111 | 111 |
| Rejected | 26 | 32 | 10 | 7 |
| Already matched completely | 141 | 126 | 0 | 0 |
| Accepted with incomplete matches | 333 | 342 | 101 | 104 |
| All target endpoints available among incomplete | 101 | 111 | 14 | 16 |
| All required joins pass the interval test | 9 | 11 | 2 | 1 |
| Common coordinates pass T2 and cutting | 9 | 11 | 2 | 1 |
| Also satisfy directed requests and retain every match | 7 | 10 | 1 | 1 |

The two 111 counts in the Program columns refer to different sets. The first is the number of initially incomplete drawings with every target endpoint available, of which 16 have an unseen target contour. The second is the number of target signed contours absent from training, counted by design. These designs can still be built from familiar components.

The [inventory](../reports/reach8_inventory.csv) distinguishes missing panel or edge capacity from assignment loss. Among the 342 incomplete Program drawings, 149 have insufficient panel or edge capacity. Another 82 have enough capacity but the initial panel or edge assignment misses target endpoints. Among the remaining 111, individual seam bounds exclude 100. At least one already matched join is impossible in 38 and a newly required join in 90. These groups overlap on 28. For Geometry, 38 and 79 overlap on 25, excluding 92 of 101. The [changes](../reports/reach8_changes.csv) count both failing designs and failing seams.

All 20 arm-specific interval survivors had shared-coordinate witnesses in the stored solutions. We restored the vertices, checked the displacement and locked coordinates, recomputed T2 and cutting and compared each independent stitch mapping before and after movement. Two Geometry solutions and one Program solution failed stable verification. No solver timeout enters the fixed-map failure count. A failed rematch on one solution does not rule out another solution.

## Which links changed?

| First difference | Geometry eligible | Geometry verified | Program eligible | Program verified |
|---|---:|---:|---:|---:|
| Number of links | 61 | 5 | 65 | 8 |
| Same count, different occupied edges | 21 | 2 | 23 | 2 |
| Same occupied edges, different partners | 19 | 0 | 23 | 0 |

For both generators every partner-only change failed at least one length bound. Of the ten successful Program replacements, five only removed links, one only added links and four did both. Geometry had two removals only, one addition only and four mixed changes. Both successes on unseen targets required adding and removing links. These are unordered link edits. The correct numerical requests and flips were also supplied. We cannot credit these successes to link removal alone.

## Allowing a different correspondence

A separate [cyclic search](../reports/reach8_searches.csv) assigns the target's ordered sewn endpoints to existing generated edges. It preserves cyclic order on each panel. Holding the initial panel map fixed found 60 Program assignments on incomplete drawings. Freeing the panel mapping found 75. The corresponding Geometry counts were 55 and 76. The broader searches left 19 and 12 designs unresolved at the 96-node limit. Their first assignments produced 53 and 58 coordinate witnesses, respectively. **None recovered complete independent correspondence after movement.** The search does not optimize for agreement with geometric matching. The first feasible assignment can differ from the original map even when that map has a valid solution. These observations concern the specific returned assignments.

The screen triggered a [blind link proposal study](stitch-source.md). The distinction between a proposed pair and a reachable, independently matched directed request determines how much room this intervention has.

## Replay

Use the private [paired study and prefix evaluations](gather-bands.md#replay), [paired contour domains](contour-domains.md#replay) and [continuation audit](generated-continuation.md) from the same images. `Study/paired` contains the 8B split. The original domain search and witness directories are `C/paired` and `J/paired`, and `G` is the exhausted-prefix grade. `Continuation` is the directory containing the sealed continuation audit's all.json. Use a private home directory `star` for these results. For sealed outputs skip the two creation commands.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
cpu=(nice -n19 "$PY" -B)
reach=("$star" "$Study/paired" "$Validation" "$REF" "$C/paired" "$J/paired" "$G" "$Continuation")
"${cpu[@]}" scripts/paired_stitch_reach.py "${reach[@]}" --first
"${cpu[@]}" scripts/paired_stitch_reach.py "${reach[@]}"
"${cpu[@]}" scripts/paired_stitch_reach.py "${reach[@]}" --published
"$PY" -B scripts/plot_stitch_reach.py
```

The check reads all 500 case records per archive and verifies original grades and inputs. Only newly addressable fixed-map cases require additional geometric computation. The cyclic figures aggregate sealed search and witness results. This replay does not repeat the cyclic search. The [daily log](../reports/daily/2026-12-19.md) records the study receipts.
