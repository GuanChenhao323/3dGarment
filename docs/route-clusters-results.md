# The same garments gained at both displacement limits

On the [fixed neutral drawings](blind-radius-results.md), signed verification improved on exactly the same 22 designs and worsened on the same one under both radii. On the remaining 477 the treatment effect was zero at both radii. A change in radius can still move both methods together. The two 4.2-point differences are one repeated effect on these inputs.

[Cross-tabulation](../reports/route_overlap.csv) · [Structure resampling](../reports/route_clusters.csv) · [Predefined check](../reports/route_stability.csv) · [Protocol](route-clusters.md)

| Contrast | Net signed verifications | Structures gaining / losing | Largest gain | Design-weighted change (points) | 95% structure interval | Equal-structure change (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Late vs Equal10 | +21 | 4 / 1 | 11 | +4.20 | 0.00 to 9.73 | +0.77 |
| Wide vs EqualWide | +21 | 4 / 1 | 11 | +4.20 | 0.00 to 9.73 | +0.77 |
| Early vs Wide | +13 | 12 / 3 | 3 | +2.60 | 0.67 to 4.54 | +1.66 |
| PreEarly vs PreLate | +26 | 23 / 2 | 3 | +5.20 | 2.97 to 7.42 | +4.19 |
| PostEarly vs PostWide | +14 | 12 / 2 | 3 | +2.80 | 0.97 to 4.69 | +1.97 |

The primary two comparisons share a neutral drawing and its initial assignment. In each, omitting any single structure left at least ten net gains. But both lower endpoints reached zero when resampling the 325 structures. The [stability criterion](route-clusters.md) failed. Giving each structure equal weight shrank the 4.2-point difference to 0.77 points. The positive result concerns this cohort and is sensitive to its composition. Signed Joint additionally tests the requests, so its larger changes cannot be attributed solely to projected geometry.

The [priority comparisons](cut-route-results.md) start from different drafts on ties. Their positive intervals address construction order, initial matching and execution together. A verification advantage does not clear the cutting or fidelity thresholds of Early or PreEarly. PostEarly passed its secondary threshold, while neither priority verified any new panel graph.

Reproduce with `python -B experiments/structure/route_clusters.py ROOT` from 1e2b1b07 with checkout and scripts on PYTHONPATH. Add `--published` to verify the completed archive. Receipt `be85faefdaec71c9553f5550fc0c798ca76458972b365dcdb7915c2f0be3277c`.
