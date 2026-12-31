# S426 · Generated structure and available commands

[Protocol](program-availability.md) · [Candidate sets](../reports/program_availability.csv) · [Cross-tabulation](../reports/program_key_transfer.csv) · [Implementation](../experiments/structure/program_availability.py)

For each of two 8B image generators we examined all 500 development attempts. The named key contains panel identifiers, edge counts, stitch endpoints and flips. We separately joined the frozen, name-independent target strata for unfamiliar signed contours and unfamiliar panel multigraphs. These three labels are different tests of novelty relative to the training split. None tests whether an external component library can express the design.

## Which targets reached a complete initial map?

Of 148 targets with a novel named key, Geometry generated a known key on 14, an unfamiliar key on 123 and rejected 11. Program returned a known key on 13, an unfamiliar key on 124 and rejected 11. Each generator achieved two complete correspondences on these targets. All four outcomes used known generated keys. None verified under the original lookup or emitted policy. On 352 familiar targets, one Program output with an unfamiliar key reached complete matching. No such Geometry output did.

| Target subset | Images | Geometry T2 | Program T2 | Geometry complete | Program complete |
|---|---:|---:|---:|---:|---:|
| All |500|109|108|141|126|
| Unfamiliar named key |148|5|3|2|2|
| Unfamiliar signed contour |111|3|2|0|0|
| Unfamiliar panel multigraph |42|1|1|0|0|

Geometry uses Procedure and Program uses Emitted for this table. T2 admits partial matching. Both generators fail to establish full correspondence on any of the 42 unfamiliar panel multigraphs. A reader which preserves the original stitches cannot change that initial result.

## What can a perfect selector recover?

We gave the evaluator access to the original independent reference assignment and let it select the best program on each complete draft. A separate, more permissive bound selects each stitch independently from the same pool. In either case a design must recover every request including direction and numerical tolerance. Incomplete attempts contribute zero. Neither bound includes projection.

| Drawing | Training pool | Whole program possible | Per-stitch choice possible | Requests with no acceptable candidate |
|---|---|---:|---:|---:|
| Geometry | Nearest one |73|73|357|
| Geometry | Up to 32 nearest |92|95|164|
| Geometry | All with this key |96|105|129|
| Program | Nearest one |68|68|303|
| Program | Up to 32 nearest |82|83|153|
| Program | All with this key |83|89|136|

Across 2,160 requests on complete Geometry drafts, the 32-candidate pool lacked the right type on 16, the right donor on another 18 and a sufficiently accurate amount on 130 more. The [blind Whole reader](program-vote-results.md) recovered every instruction on 80 images. A perfect selector could recover 12 additional sets without changing its candidate list. Independently mixing commands adds only three beyond the 92. Even searching every exact-key row leaves 113 individual values uncovered. A selector alone therefore cannot solve the instruction problem.

The Program diagnostic uses its geometry and partner choices without its emitted commands. It has 1,854 requests on complete inputs. An empty pool provides no type for any stitch. In the CSV, `closest` sums the minimum number of incorrect commands in any single vector per image, while the last column above sums the disjoint type, side and value failures under independent recombination. The oracle analyses do not change inference or the reserved test.

[Reproduction commands and sealed archive hashes](program-vote-results.md#reproduction)
