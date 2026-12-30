# S370. Can predicted chord directions help a bounded edit?

The exploratory S369 gate passed because the fallback cost Late a cut. It did not repair Early. Preserve the original failed S368 gate. We now test an editing mechanism without reference targets, subset identifiers, correctness labels or score-based selection. The S368 redrawing could move a corner 138 mm. This test enforces the **same origin and 10 mm limit for every arm**.

## Requested edit

Use the existing image-generated S349 A drawing after its original projection with Aligned commands. Among its predicted gathers choose the longest receiving edge that admits a change of 25 mm in the requested donor length at that receiver length. Increase the ratio if the result is at most 3.0, otherwise decrease if the result is at least 1.10. Break ties in stitch order. Change just this command, keeping its donor. This specifies a new ratio. The actual receiver may also move. Report its movement. Keep the 500-design count, all attempts, no-gather and range exclusions, and the subset initially satisfying all commands and passing cutting. No image or garment is replaced.

## Same feasible set

A change of command can alter the neural drawing. Regenerate coordinates twice at the original image, connectivity and frozen Coupled weights and require exact reproduction of A. Read only chord directions from the redrawn edit proposal. For a nondegenerate edge under endpoint similarity its length is a constant times its chord norm. Use the proposed unit chord as the first linearization direction for that norm, keeping every displacement variable relative to the original **solved** drawing. Start relinearization two through five at the latest absolute proposal. Every LP has the same movement and seam tolerance settings as S347. Re-evaluate actual curve lengths. Vertices and Bézier control points must stay within 10 mm L1, and arc chords stay fixed. Invalid proposals and unsuccessful solves remain failures.

Compare the edited direction with the original direction (standard Turn) and the reflected direction (reverse the angular change around each original chord). Count early stop reasons, maximum point motion, absolute change of the selected receiving length and the sum of vertex motions. Retain unchanged stitch addresses and require all commands to pass at 3 mm and a clean cut. Also report the unprojected neural proposals separately for scale. They have no editing budget and are never used as the measured edit.

Advance this initialization only for at least five extra clean and compliant results over standard Turn and a strict advantage over reflected directions on initially clean and compliant designs. Require no decline in total successes on all attempts. If the first linearization fails more often, inspect feasibility of the linear constraints before considering a learned direction loss. No reference-based generation claim follows from this user-specified command test.
