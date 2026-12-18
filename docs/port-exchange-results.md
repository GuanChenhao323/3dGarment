# Where the image plans lose correspondence

On [the common generated outlines](role-drawing-results.md), the first obstruction to a full initial geometric stitch match is usually structural for unfamiliar designs. Of 42 designs with unseen anonymous multigraphs, 38 have the wrong multigraph. Four have the right one, including two with the exact signed contour. For all four, matching every stitch would require a higher panel assignment cost under the original geometric metric. Merely changing how individual edges are paired at an optimal panel assignment cannot resolve them. This identifies disagreement with the cost, without certifying either assignment as the physically correct one.

| First obstruction | All 500 | Unseen contours 111 | Unseen graphs 42 |
|---|---:|---:|---:|
| Panel count |89|46|21|
| Stitch count |82|29|14|
| Degrees |10|5|3|
| Multiplicities after degree agreement |0|0|0|
| Panel assignment cost |114|23|4|
| Edge assignment cost |23|0|0|
| Tied alternative |1|1|0|
| Complete at original correspondence |181|7|0|

Of the 21 novel panel-count misses, 15 omitted panels on net. Of the 14 novel stitch-count misses at equal panel count, ten changed the simple adjacency between distinct panels. Only one of these 14 reached matching signed sewn order after synchronized seam contraction. On all images the analogous count was 14/82. No enumeration limit was reached. [First obstructions](../reports/exchange_first.csv) · [earlier Joint drawings](neutral-correspondence-results.md).

## What one exchange can fix

The [protocol](port-exchanges.md) compares Latent to the reference in the named prediction space. Link groups own stitched endpoints. At an address where both plans require a stitch but different link groups own it, replacing just one owner creates a collision or a hole. If one plan leaves the address free or absent, changing the active owner requires the mask to change with it. Connecting all such pairs yields the minimal blocks of decisions that must move together to preserve the port equalities. Global limits are applied separately. Every candidate is compiled and its multigraph checked up to relabeling.

| Diagnostic on graph errors | All | Unseen contours | Unseen graphs |
|---|---:|---:|---:|
| Wrong graphs |181|80|38|
| All named target options available in training |176|75|36|
| Multiple changed blocks |127|63|31|
| Any one target block recovers graph |92|37|16|
| Recovered using an available block |88|33|14|
| Also leaves another difference unchanged |36|18|8|
| Also replaces at most four groups |3|1|0|

Among the 88 in-menu successes, 52 replace the entire difference. Only 36/181 (19.9%) meet the proper partial repair criterion, below the 25% gate. A block can touch many panels and links. This test cannot rule out a different local repair, a different choice of names or an alternative segmentation. No repaired case contributes to generation results. [Exchange counts](../reports/exchange_reach.csv) · [Implementation](../scripts/port_exchanges.py) · [Executable audit](../scripts/audit_port_exchanges.py).
