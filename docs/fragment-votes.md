# Can a larger fragment inventory recover unseen sewing orders?

On the [panel splice](panel-splices.md) development subset, only 21 of 54 target action sequences can be made from two training fragments. All 21 admit internal cuts and distinct training sources. Restricting each source to the 32 most similar training sequences leaves four targets, and increasing the depth to 512 leaves thirteen. None survived the original cap of 64 candidates. These [depth counts](../reports/panel_splice_depth.csv) use the target for diagnosis only.

## Search and selection

We indexed 4,154 distinct sequences from 10,000 training examples. At each internal panel boundary we recorded the ordered flip bits of open seams. A prefix can connect to a suffix with the same state. Sequence rank r starts at zero and uses the closest example by cosine similarity of standardized image features. Its weight (1 + r/8)⁻² is divided equally between its cuts. We sum contributions to each prefix and suffix separately. Conditional multiplies the two sums and divides by the total weight passing through their shared state. Each fragment uses its nearest representative. We discard pairs with identical representatives, which may omit legal alternatives. A heap enumerates combinations until we have 64 distinct legal proposals absent from the normalized training inventory.

The [topology table](../reports/fragment_vote_topology.csv) separates any exact match among proposals from the single choice after merging with the original list. Geometry-model rescoring also changes 195 original choices without adding a single proposal.

| Proposal score | Any exact / 500 | Any exact / 54 | First exact after merge / 500 |
|---|---:|---:|---:|
| Original restricted search | 50 | 1 | 178 |
| Closest representatives | 50 | 1 | 179 |
| Product | 54 | 0 | 180 |
| Conditional | 59 | 2 | 180 |

We then held the scorer fixed within each pair and drew the selected sequence with Separate. Each row uses all 500 images. Average combines the two mean log probabilities with equal weights.

| Scorer | Verified before | Verified after | Gained | Lost |
|---|---:|---:|---:|---:|
| Native Detached | 111 | 111 | 0 | 0 |
| Geometry Plain | 112 | 110 | 0 | 2 |
| Average | 111 | 111 | 0 | 0 |

The [selected drawings](../reports/fragment_selection.csv) and [paired changes](../reports/fragment_selection_pairs.csv) show no complete correspondence on the 54 designs under any of these six policies. With Native, the added candidates change 18 sequences including all 15 empty searches. Mean panel IoU rises from 0.701204 to 0.717006 with missing predictions scored as zero.

## What accounts for the IoU gain?

In the [fallback controls](../reports/empty_beam_controls.csv), replacing only the 15 empty searches with Conditional yields 0.717365 IoU. Retrieving a single nearest training sequence and drawing it from the query image yields 0.718836. Both recover all 15 outputs. Widening the original search to 16 or 32 returns two or four drawings respectively. Open returns four. No fallback achieves complete correspondence for any of the 15. On the other 485 designs, merging changes IoU from 0.722890 to 0.722521 and pairing F1 from 0.734743 to 0.736510. We keep the original generator for the geometry comparison.

## Reproduction

Use the [panel splice archives](panel-splices.md#reproduction) and [prior and training paths](selective-ease.md). Set V to a fresh directory under the server home. Keep all individual outputs there. Run each pilot before its full development run.

```bash
set -e
for flag in --first ""; do
  "${py[@]}" scripts/audit_splice_depth.py "${args[@]:0:4}" "$PAIR" "$J/full" "$J/blind" "$J/score" "$V/depth" $flag
  "${py[@]}" scripts/predict_fragment_votes.py "${args[@]:0:4}" "$J/blind" "$B/guided" "$V/blind" $flag
done
"${py[@]}" scripts/score_fragment_votes.py "${args[1]}" "$PAIR" "$REF" "$V/blind" "$B/guided" "$J/score" "$V/topology"
for flag in --first ""; do
  "${py[@]}" scripts/draw_fragment_votes.py "${args[@]}" "$A/full/fit" "$C/full" "$Rcv/full/fit" "$H/full" "$F/full" "$V/blind" "$B/guided" "$F/draw" "$V/draw" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_fragment_votes.py "$PAIR" "$REF" "$V/draw" "$F/grade" "$B/structure" "$V/topology" "$V/grade" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/draw_empty_beams.py "${args[@]}" "$A/full/fit" "$C/full" "$Rcv/full/fit" "$H/full" "$F/full" "$J/blind" "$B/guided" "$V/draw" "$V/fallback" $flag
done
"${py[@]}" scripts/grade_empty_beams.py "$PAIR" "$REF" "$V/fallback" "$V/grade" "$V/score"
python -B -m unittest tests.test_fragment_tables
```
