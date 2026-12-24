# Image-only plans expose a trade-off between gathers and ordinary seams

[Transfer protocol](image-closure.md) · [Scores](../reports/image_closure.csv) · [Paired bounds](../reports/image_closure_pairs.csv) · [Reference families](../reports/image_closure_families.csv) · [Cluster protocol](closure-clusters.md) · [Bootstrap](../reports/image_closure_clusters.csv)

All 500 development inputs use the original image-only Joint plan and the same free vectors. The four closures were saved before scoring. Separate predicts equality and directed gathers. It does not represent ease. Changing closure leaves 199 incompatible signed orders unchanged. The other 301 admit at least one cyclic correspondence preserving partners and flips, covering 6,452 seams. The following counts describe the geometry **before** the final projection. They neither replace geometric matching nor certify an assembled garment.

| Closure | Minimum excluded seams | Minimum over 3 mm | Initial cutting failures among 301 | Compatible and no exclusions out of 500 |
|---|---:|---:|---:|---:|
| Free | 468 | 4,318 | 24 | 164 |
| Equal | 610 | 1,056 | 32 | 160 |
| Predicted | 371 | 1,007 | 27 | 190 |
| Shift by one | 918 | 1,744 | 32 | 136 |

An exclusion means no independently permitted lengths within the relaxed 10 mm endpoint budget meet the reference relation within 3 mm. A design with no exclusions on one map may still lack a joint solution because vertices are shared. The [common-map optimization](novel-closure-results.md) asks whether selecting a different correspondence could explain the difference between arms. With one shared map, Predicted saves 75–118 exclusions versus Free, 175–239 versus Equal and 495–562 versus Shift. Against Equal, 72 designs improve for every map, 26 worsen, 176 tie and 27 depend on the map. Each individual minimum in the first table is computed separately.

| Reference family | Seams | Fewer exclusions versus Equal | Fewer current violations versus Equal |
|---|---:|---:|---:|
| Equal | 4,862 | −52 to −38 | −70 to −56 |
| Ease | 562 | −65 to −62 | −85 to −83 |
| Gather | 1,028 | 291 to 340 | 183 to 190 |
| All | 6,452 | 175 to 239 | 28 to 51 |

These intervals bound shared-map contrasts. Endpoints across families can require different maps. The aggregate benefit comes from gather targets. The direction reverses on both other families. [Locate the losses](gather-location-results.md) using the actual addresses that received predicted requests.

**Transfer limits.** Among 111 unfamiliar signed contours, 29 have a compatible order. Predicted saves 26–27 exclusions over Equal, with 25 extra current violations. Among the 42 new panel multigraphs, four have a compatible order. Predicted has two more exclusions than Equal and six more violations. Neither method escapes all exclusions on any of the 42. The [supplied histogram experiment](novel-closure-results.md) has different coverage and cannot stand in for image-only performance.

## Sensitivity to repeated designs

Resampling 325 exact contour groups gives a descriptive 95% range of 0.182–0.642 fewer excluded seams per input versus equality. Resampling 267 groups after merging free edges gives 0.165–0.648. Dropping any single group leaves at least 151 fewer exclusions under the worst shared map. The increase from 160 to 190 compatible drawings with no exclusions is 6.0 percentage points, with ranges of 2.75–9.11 and 2.84–9.19 points. Current violations are less stable. Both ranges include zero and leaving out one exact group can reverse the conservative gain. No held-out claim follows.

## What this comparison isolates

[SewFusion, Method](https://arxiv.org/html/2609.23548v1) conditions panel geometry on discrete topology and exposes its geometry model to generated topology in training. Our paired intervention fixes an already generated topology, image and initial vectors, then varies how seam requests enter closure. [Suzuki and colleagues, Section 6](https://arxiv.org/html/2612.24894v1#S6) discuss the limits of inferring seam agreement from final panel dimensions. We retain individual seam residuals alongside the displacement test. We have not run these papers' models head to head.

S125 at 5ac408c0. Drawings fc18b342b683282c67224caef003c6d9eb7d8f14bd00969155cfa68232aa9ce5. Grades ce46a95a324873a31be7bf2f07dd4f5651b181d12824f47be21ee032527294b5. S126 at 54b0a867. Groups fd431bdf1ae9b46c7f039ecb533b30d77a4fdfc1822fed8af3603c88754cb5fc.
