# Edge contacts precede the persistent integration crossings

We replayed six source placements that began clear at 25 mm resolution, using the [registered definition of first contact](crossing-update.md). Five had at least one terminal pair that entered during integration. In each of those five, **every such pair first touched along two edge interiors** on the interpolated update. The sixth design had no qualifying integration pair. Sewing alone gave the same five votes. The two conditions reuse the same six sources.

| Condition | Integration pairs still intersecting | Edge first | No direct vertex response | Insufficient in isolation | Clear in isolation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sewing with body | 9 | 9 | 4 | 4 | 1 |
| Sewing alone | 7 | 7 | 4 | 3 | 0 |

The [direct responses](assembly-substeps-results.md) act later than the integration update. A vertex response can be present even after an edge crossing. One response cleared its pair in isolation although the actual step ended with that pair intersecting. Contact identity alone cannot tell us whether adding an edge response will help.

There are two distinct additional groups. Seven entry pairs with the body and five without it cleared by the end of the substep. Six and five respectively first touched along edges. Five further pairs in each condition entered during vertex correction. With the body all five began as vertex–face contacts. Without the body four began as edge–edge contacts and one as vertex–face. Across the two conditions all 21 and 17 selected transitions passed the independent bracket check. Face pairs from one garment may share edges and do not constitute independent trials.

The [design votes](../reports/swept_pair_votes.csv) exceed the threshold for a targeted edge response probe. The [event counts](../reports/swept_pair_types.csv) describe zero-thickness contacts within a recorded update under linear interpolation. This selects known failures using their endpoints. It gives no estimate of real-time detector recall or successful assembly, and no comparison of generated garments. Keep the simulator fixed.

## Reproduction

Use the [original environment and inputs](assembly-substeps-results.md), with SymPy for rational polynomial intervals. For a fresh archive run with `--first`, then without a flag. For the sealed archive repeat all trajectories and table comparisons with the commands below.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_swept_pair.py tests/test_swept_pair_reports.py
"${cpu[@]}" -m experiments.assembly.crossing_update "$val" "$addr" "$refs" "$star" --published
```
