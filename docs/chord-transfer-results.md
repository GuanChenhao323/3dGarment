# Smaller chord errors survived projection, with five fewer seam violations

[Training plan](chord-frame.md) · [Fixed-map protocol](chord-transfer.md) · [Scores](../reports/chord_transfer.csv) · [Paired changes](../reports/chord_transfer_pairs.csv)

On the 177 exact image plans, use the same legal alignment selected for the original Free model in the [boundary diagnosis](boundary-swap-results.md). This uses target topology and vertices and may favor Free. The generator and solver never received this map. The test removes changes in assignment from the comparison. All 177 had usable outputs for all heads at both stages. These are conditional measurements. The 500-image comparison independently rematches each drawing.

| Stage | Head | Frame loss | Chord error (mm) | Vertex error (mm) | Failing seams | All lengths pass | Also pass T1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Closed | Free | .089452 | 37.929 | 28.132 | 559 | 85 | 82 |
| Closed | Frame | .086547 | 37.557 | 27.942 | 554 | 85 | 84 |
| Solved | Free | .089458 | 37.938 | 28.142 | 554 | 87 | 84 |
| Solved | Axial | .087590 | 37.798 | 28.114 | 552 | 87 | 86 |
| Solved | Cross | .086702 | 37.451 | 27.874 | 551 | 87 | 86 |
| Solved | Frame | .086601 | 37.558 | 27.946 | 549 | 87 | 86 |

The first three measures average within each design and then across designs. Chord error measures a vector difference. Vertex error removes per-panel translation. Seam counts use all 3,927 declarations. Report columns ending in `_micro` multiply their quantities by one million, including millimeter values.

After solving, the mean Frame loss difference versus Free was −.002856 (paired design interval −.003687 to −.002084). Frame recovered six length passes and lost one among individual seams. The net improvement was one seam on each of five designs. No design changed whether every seam passed. The two additional combined passes came from clearing T1 on drawings where all lengths already passed. Across all 177, five cut failures were resolved and three introduced. This pattern warrants separating contour fidelity and cutting from the execution of length requests.

Among the 59 original geometric misses, Frame reduced post-solve failures from 376 to 372 on 1,694 seams. The same nine designs met every length and the same eight also passed T1. Four of the 59 were new panel graphs. On those, the count fell from 52 to 50 on 212 seams, with no complete length pass. Related designs may share a contour. The intervals describe this development sample only.

## Reproduction

Use the sealed S141 predictions and S139 map. Run `python -B experiments/structure/chord_transfer.py "$star" "$paired" "$refs"` in the private research environment. Add `--published` to replay. The implementation looks up both edge addresses directly. An earlier pilot still let the geometric matcher rename panels, so it stopped before saving any sample. The corrected pilot tests a panel exchange explicitly.

For the post hoc membership check, count the pairs of binary values for `length`, `ready` and `cut` in each eligible record's `stages.solved` for Free and Frame. For per-seam changes compare the aligned `flags` lists.

Training 627eb179, receipt 715721518462e33ff4d0d8dacccbe919a294d41a241387f8283ada7c814c7b11. Drawing 63879459, receipt 6f2273bc412437c2881f227edc28282b80f878146dcadaaeab0c96ed7dbdf213. Diagnostic e70bf560, first 166b6688a44b129c64188d39e0ab954363e8fc6f66ae595934229ee2aa6c3d59 and full ab78f008202e97a45b8fd96aed49c91013622b36a7e7ac6c698a5d8ba0ab544e.
