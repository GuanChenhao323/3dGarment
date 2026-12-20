# How much of an 8B draft can stay fixed?

[Design and decision rule](panel-excision.md) · [Code](../scripts/audit_panel_excision.py) · [First discrepancies](../reports/excision_obstacles.csv) · [Replacement opportunities](../reports/excision_opportunities.csv)

The two 8B adapters each predicted a different number of panels from the reference on 66 of 111 development images with an unfamiliar signed contour. Geometry undercounted on 48 and Program on 50. The equality of the two totals need not imply the same 66 designs.

## Where does the comparison break down?

Each row partitions all inputs. Preserve complete original matches first. For the remainder, check counts before graph structure and assignment. Degree is the multiset of incident stitch counts, with self seams counted twice. Graph mismatch after degrees compares anonymous panel multigraphs. Panel mismatch after graph agreement means the centered shape assignment fails to realize the available incidence. Within-panel failures are what remains. Counts include isolated panels. The attribution depends on order. Matching every stitch geometrically need not imply identical free boundaries or the same number of isolated panels.

| Inputs | Draft | Rejected | Fewer / more panels | Fewer / more stitches | Degree | Graph | Panel map | Within panels | Complete |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | Geometry | 26 | 103 / 50 | 69 / 39 | 21 | 0 | 36 | 15 | 141 |
| 500 | Program | 32 | 114 / 58 | 63 / 37 | 10 | 1 | 43 | 16 | 126 |
| 111 | Geometry | 10 | 48 / 18 | 16 / 13 | 6 | 0 | 0 | 0 | 0 |
| 111 | Program | 7 | 50 / 16 | 20 / 13 | 1 | 1 | 2 | 1 | 0 |
| 42 | Geometry | 6 | 22 / 6 | 5 / 2 | 1 | 0 | 0 | 0 | 0 |
| 42 | Program | 3 | 24 / 6 | 7 / 1 | 1 | 0 | 0 | 0 | 0 |

On the 42 designs with a panel multigraph absent from training, neither model produced a matching graph. This split measures training novelty. It does not certify designs outside the source library.

## Could the same inputs work after a local change?

The table allows the evaluator to take either draft per image. Exact checks every slot and flip. Free merges runs of unstitched edges. Both also contracts synchronized stitched segments between distinct panels. The last two columns concern a different test, starting with drafts without exact agreement on either arm.

| Inputs | Exact | Free | Both | Additional with fixed ports | Additional with relaxed ports, including fixed |
|---|---:|---:|---:|---:|---:|
| All 500 | 130 | 199 | 205 | 53 | 90 |
| Unseen contours 111 | 0 | 2 | 3 | 4 | 9 |
| Unseen graphs 42 | 0 | 0 | 0 | 2 | 4 |

For the local test remove up to two panels on each side. Preserve at least half the panels in each drawing and a complete internal seam. Each retained boundary must agree up to rotation under one joint panel permutation. We cap each cut edge with a dummy ring whose size occurs on neither retained side. This preserves the cut location and flip while forgetting the identity of the removed partner. The relaxed version treats each such edge as unstitched, allowing new external attachments. A witness stores both removal sets privately. Neither test checks coordinates.

On the 111, all four fixed opportunities required two removals on at least one side. Relaxation added five cases. The one extra agreement from paired contraction lay on a design containing a target run with different drafting instructions. The test does not locate the difference in that particular run. None of these increments reached the registered 12 designs. We moved to [candidate generation from larger connected groups](connected-donors.md). These counts leave open changes to more panels, different edge subdivisions and edits that change retained internal seams.

## Reproduction

Use the [existing validation and training archives](shape-map-results.md#reproduction). The first two commands create the pilot and full run in a new private output location containing the upstream archives. The third rebuilds all rows against the sealed archive and checks both aggregate files byte for byte.

```bash
nice -n19 "$py" -B scripts/audit_panel_excision.py "$val" "$addr" "$refs" "$star" --first
nice -n19 "$py" -B scripts/audit_panel_excision.py "$val" "$addr" "$refs" "$star"
nice -n19 "$py" -B scripts/audit_panel_excision.py "$val" "$addr" "$refs" "$star" --published
```
