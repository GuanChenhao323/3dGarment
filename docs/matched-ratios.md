# What can correct ratios rescue on a generated sewing graph?

The [image generator](part-auxiliary.md) selects its own panels, edges and partners. On the [Late vector model](panel-vectors.md), replacing eligible ratios at both stages raised independent verification from 110 to 142 of 500. Every additional verification had the same initial correspondence as Late. None was on a new graph. These are **privileged diagnostic interventions** on the repeatedly examined development split. They quantify room for improvement and cannot be used as autonomous generation results.

![Fixed errors and independent verification for nonmodal designs](../paper/matched_ratios.svg)

## Intervention

Use the original Late drawing before downstream projection to identify matches to the independent reference. Freeze those addresses. The 485 accepted generations contain 8,983 matched pairs with 1,104 reference gathers. Of those gathers, 870 already have the correct predicted role and donor, 24 are reversed and 210 are missing. Another 171 matched non-gather seams were predicted as gathered. Keep every unpaired prediction untouched. No arm rewires a stitch.

* **Late** uses the learned amounts throughout. Its scores and geometry are read from the sealed archive.
* **Solver** substitutes reference ratios only on the 870 eligible gathers, after the original panel closure. It preserves the starting geometry exactly.
* **Amount** makes the same substitutions before panel closure and during projection. It changes 832 numeric fields. The underlying predicted vectors, curvature controls, partner indices and donor predictions are identical.
* **Roles** additionally inserts missing gathers, corrects reversed donors and removes false gathers on matched pairs at both stages. It retains the generator's equality approximation for ease. The independent checker retains the original reference allowances.

All arms have the same 10 mm displacement budget from their own closed drawing. Changing a target before closure changes that starting drawing, so total movement from Late is not bounded by 10 mm. Verification requires a complete initial correspondence, directed residuals within 3 mm, clean cutting, stable rematching and T2. We rematch each new drawing independently and keep all 15 rejected paths in the denominator. Separately, we measure projected geometry against the original Late assignments to isolate changes on the same seams.

## Results

| Intervention | Fixed errors / 8,983 | Complete | T2 | Verified / 500 | Exact verified | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Late | 1,039 | 181 | 171 | 110 | 77 | .70109 | .71219 |
| Solver | 628 | 181 | 197 | 129 | 90 | .70096 | .70767 |
| Amount | 408 | 180 | 220 | 142 | 100 | .70074 | .70646 |
| Roles | 13 | 176 | 263 | 164 | 116 | .70128 | .70059 |

[Full results](../reports/matched_ratios_500.csv) use fresh correspondences, including for the over-tolerance column. The fixed errors above come from the [coverage table](../reports/matched_ratios_coverage.csv), summing the complete and partial strata only. For example, Amount removed 632 previous errors and introduced one, leaving 408 at fixed addresses. Independently rematched, it scored 407 on 8,874 pairs. Roles left 13 fixed errors and 23 rematched errors. Never combine the two denominators.

[Paired contrasts](../reports/matched_ratios_pairs.csv) give the following development estimates. These intervals resample designs, without adjusting for repeated experiments on this split.

* Amount gains 32 verifications and loses none against Late, +6.4 percentage points (95% interval +4.4 to +8.6). All gains occur among the 62 initially complete nonmodal designs. Of the 32, 23 have exact topology. The mean stitch F1 change is −0.00573 (−0.00913 to −0.00267). The geometry-sensitive panel and edge assignments used in [stitch F1](../sewable/eval/metrics.py) can change even when the graph is held fixed.
* Amount gains 14 and loses one against Solver, +2.6 points (+1.2 to +4.2). The results support testing learned numerical instructions before closure. The [earlier drawing intervention](plain-limits.md) used a different coordinate predictor and a different set of matched addresses.
* Roles gains 22 more with no losses against Amount. Against Late it changes the initial map on 86 designs. All 54 additional successes retain the original correspondence.

On 111 graphs absent from the training graph inventory, all four arms verify the same four designs. These four have no matched reference gathers. For the 93 nonmodal unseen designs, ten attempts were rejected and none of the 83 accepted drawings had a complete match. At fixed addresses, the 251 errors fall to 101 with Amount and two with Roles. Even the latter still yields zero verified nonmodal unseen designs. This split measures novelty within a procedural dataset. It gives no evidence of coverage outside a component library.

## Can differences in subdivision explain the missing graphs?

We examined this separately because the [source program](data_card_freeze.md) can split two sewn interfaces into matching pieces. Form a maximal run only when two different panels have consecutive edges on both sides, with identical flip bits and matching direction. Advance the other boundary backwards for flipped stitching. Preserve self-stitches and fully circular interfaces without a distinguished break. Store both cyclic edge lists, the run's pair and flip, and each constituent rule oriented relative to canonical endpoint order. Expand and check every original undirected edge pair and flip. This test compares graphs, with no change to the required geometric or per-seam scores.

| Topological criterion | All 500 | Unseen 111 | Nonmodal unseen 93 |
|---|---:|---:|---:|
| Exact | 183 | 2 | 0 |
| Ignore consecutive free subdivisions | 265 | 7 | 2 |
| Ignore paired subdivisions | 190 | 3 | 1 |
| Ignore both | 275 | 8 | 3 |

The [subdivision audit](../reports/paired_subdivisions_500.csv) found 919 multi-edge reference runs. Of these, 370 contain different types, directions or numerical values. Merging their declarations would discard information. Over free-edge collapse alone, ignoring paired subdivisions adds ten matches in all, only one among the 93. This comparison does not cover all possible resegmentations. We defer a dedicated span decoder.

## Decision

The [previous beam audit](plain-limits.md) found no candidate with the reference stitch count in 64 of these 93 cases, including ten with no complete output. Correcting quantities on the selected path leaves that problem intact. [SewFusion](https://arxiv.org/html/2609.23548v1) separates sequential topology from continuous panel geometry and trains on predicted contexts. Our next comparison should change the generation of addresses while holding the downstream geometry and relation heads fixed. Score the selected graph and the eight-candidate set separately. A gain only in candidate coverage calls for selection work. A lack of coverage calls for a different sequence representation. Keep the original verified endpoint and fidelity metrics.

## Reproduction

Continue from the [panel-vector setup](panel-vectors.md#reproduction) with the full fit and the matching frozen score directory. Use a fresh server home directory M. Run the pilot and then reuse those eight case files in the full check. This accesses private development artifacts only. No formal test input is read.

```bash
set -e
mkdir -p "$M"
for flag in --first ""; do
  "${py[@]}" scripts/intervene_matched_ratios.py "${args[@]}" "$PAIR" "$REF" "$A/full/pred" "$H/draw" "$H/grade" "$M/ratios" --workers 3 $flag
  "${py[@]}" scripts/paired_subdivisions.py "$PAIR" "$H/draw" "$H/grade" "$M/subdivision" $flag
done
python -B -m unittest discover -s tests -p test_matched_ratio_tables.py
python -B scripts/plot_matched_ratios.py
```

The [daily record](../reports/daily/2026-12-13.md) identifies the implementation commits and reuse check. Published tables contain aggregate counts and scaled metrics only.

The [address generation study](live-address.md) evaluates two reversible pointer rankings and a separate action-family loss, including geometry and independent verification for all four decoders.
