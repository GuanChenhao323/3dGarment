# S274–276. Exact sewing plans still leave a panel assignment problem

[Drawing intervention](novel-realization.md) · [Panel restrictions](novel-panel-slots.md) · [Source audit](novel-reference.md) · [Reproduction](novel-realization-replay.md)

Giving Coupled the intended sewing layout and all program declarations led to **3 joint passes in 42 designs**. The autonomous version passed none. On the supplied addresses 36 met all length requests. Only 17 of those also passed cutting. All 14 remaining losses between that check and the joint criterion lacked a complete initial geometric match. The correct panel map let the ordinary edge matcher recover every stitch on those 14. This last check uses information unavailable to a generator.

## What the drawings achieved

All 42 designs have panel multigraphs absent from training. This is a development subset from the same procedural source. It does not establish generalization beyond that library. The supplied action sequence encodes the number and order of edges and the exact directed sewing layout. The image model predicts all coordinates, curve types, controls and placement. Free uses identical raw coordinates under both policies. Late applies length allocation to the frozen vectors. Coupled learned with the allocation step. Each solution has its own 10 mm L1 radius about its starting drawing. All 42 produced valid outputs in every arm.

| Layout and command input | All intended lengths before → after | Also cut after | Complete initial match | Joint after | Cut failures after | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Autonomous Coupled | unavailable | unavailable | 1 | 0 | 25 | .6521 | .5358 |
| Supplied, Free reader | 0 → 1 | 1 | 8 | 1 | 19 | .7013 | .7067 |
| Supplied, Free declarations | 0 → 1 | 1 | 8 | 1 | 18 | .7013 | .7309 |
| Supplied, Late declarations | 17 → 35 | 16 | 4 | 3 | 25 | .6995 | .7686 |
| Supplied, Coupled equality | 2 → 2 | 2 | 4 | 1 | 27 | .6785 | .6741 |
| Supplied, Coupled reader | 1 → 1 | 1 | 4 | 1 | 23 | .6989 | .7154 |
| Supplied, Coupled declarations | 27 → 36 | 17 | 5 | 3 | 25 | .7075 | .7557 |

[Full raw and solved counts](../reports/novel_realization.csv) · [Paired differences](../reports/novel_realization_pairs.csv)

The supplied-layout reader uses the independent image head. Height uses its own planner and command policy. A comparison between those rows changes both sources of information. The declarations and reader rows of Coupled instead use identical layout inputs. Declarations improved all-seam compliance on the intended addresses by 35 designs but joint success by only two. Late and Coupled under declarations passed the same three jointly. All three already passed on the raw Coupled drawing. The final solve brought nine more drawings within all intended lengths in aggregate, with no additional joint success. Of the five complete initial assignments under Coupled declarations, all five had correct programs and two failed cutting. In total 25 drawings failed cutting. These failures overlap with incomplete matches.

## Where the other 14 went

[Assignment counts](../reports/novel_panel_slots.csv). For Coupled with declarations, match initial panels by centered outline Chamfer and keep the geometric edge matcher unchanged. Restrict admissible panel pairs as below. No drawing or joint score changes.

| Allowed panel pairs | Stitches / 2,194 | Complete / 42 | Complete on the 14 losses |
|---|---:|---:|---:|
| All | 1,652 | 5 | 0 |
| Same edge count | 1,777 | 10 | 3 |
| Also same number of sewn edges | 1,806 | 10 | 3 |
| Supplied panel identity | 2,169 | 33 | 14 |

Pinning the panels recovered 28 of 37 incomplete designs and lost none. Nine still had within-panel errors. Among the 14 otherwise feasible drawings all 775 stitches matched on the intended panels, up from 610. Each required positive extra total outline cost and four exceeded 2 mm. A tie-breaking change alone would leave all 14 unresolved. Complete unordered stitch matching ignores flips and by itself does not certify directed length, T2 or stable rematching.

## The source is an imperfect geometric witness

[By relation](../reports/novel_reference.csv) · [By reference compliance](../reports/novel_reference_groups.csv). We checked the same 2,194 directed declarations at a 3 mm threshold. Stored lengths missed 94. Recomputing from the source curves introduced two gather misses and cleared one equality miss. Anonymous serialization changed zero decisions. Of the 95 misses, 53 were equality, two ease and 40 gather. The generated Coupled drawing after solving missed 27 on the intended addresses. None coincided with those 95. The source deviations therefore cannot account directly for the remaining generated misses. The audit cannot recover precision lost before the stored lengths were recorded.

Only 14 source designs met every declaration under decoded lengths. Four of those also failed cutting. Even on these 14, the generated drawing with declarations matched completely on three and passed jointly on one. We keep all 42 in the analysis. A declaration specifies the intended operation. It does not guarantee the stored coordinates already satisfy it.

## Decision

The 3/42 outcome falls below the registered 21-design threshold. Prioritize the geometry of panels with distinct sewing roles and the cut defects before another reader fit. The [earlier graph loss](curve-assignment-results.md) increased some assignment counts without improving verification over its shape control. A new intervention should have to preserve both cutting and intended-length compliance where it restores a match.

[SewFusion](https://arxiv.org/html/2609.23548v1) exposes its geometry generator to predicted topology while training against target geometry. This can address a mismatch between training and inference. Here many failures persist with the target topology itself. A useful next test would compare relative outlines of panels joined to different neighbors, separating the scale of each outline from the local shape at the sewn ports. Use the true panel identities for supervision and diagnosis only. Keep the original independent assignment at evaluation.
