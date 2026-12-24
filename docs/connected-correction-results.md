# Retaining motion outside connected corrections

[Endpoint audit](advice-neighbors.md) · [Trigger groups](../reports/advice_neighbors.csv) · [Before geometry checks](../reports/advice_feasibility.csv) · [Drawing protocol](connected-correction.md) · [Final scores](../reports/connected_scores.csv) · [Paired differences](../reports/connected_pairs.csv) · [Decision](../reports/connected_gate.csv)

![New failures, continuous progress, net repairs and cutting failures](../paper/connected_motion.svg)

On Program, switching only the relevant connected groups reduced new directed failures from 136 to 45, with 17 fewer repairs. This gained 74 net repairs and kept 90.5% of the full projection's reduction in excess length. The number of complete, independently verified patterns remained 76 of 500. Geometry passed the retention requirement narrowly and lost 11 net repairs. This is evidence for controlling the cost of a correction on the development drawings. It leaves open whether predicting relations beats retrieval.

## Which endpoints change?

The [previous method](second-estimate-results.md) sometimes switched a whole drawing to [Minimum](partial-projection-results.md) because one join would otherwise fail under a second reader. We first retain its Cut intervention whenever the full drawing fails the generated geometry screen and still has unmet requests. On the remaining extra switches, a trigger is a second-reader request that passes in the raw drawing, fails in the projection and passes under Minimum. For each stitch collect the endpoints on both sides whose positions differ between the two candidates. Starting from triggers, follow stitches through shared changed endpoints. Use Minimum positions there and projected positions elsewhere. This preserves the endpoint choices on both sides of any affected request. A free edge can still span two choices. We check the combined drawing and revert to Cut if it fails.

All choices used generated drawings, predicted instructions and a second training lookup. We kept all 500 inputs, including 32 Program and 26 Geometry rejections. The classifier of instruction correctness and independent references below were available only to the audit. S187 evaluated length transitions at original matches. S188 separately constructed coordinates without loading any audit labels, sealed every choice, then checked the actual drawings.

## Why locality mattered

On Program, Advice made 70 extra switches compared with Cut. Of 231 triggers, 96 lacked a reference match. On the 135 matched triggers, switching avoided 87 new failures and gave up three repairs. In 85 of those 87 avoided failures the emitted instruction was wrong and Procedure was within tolerance. Neighboring stitches avoided one more failure. Separate stitches avoided none, lost two repairs and lost 530 mm of improvement. Keeping their projected positions recovered this last amount.

On Geometry, Advice made 12 extra switches. Nine of 18 triggers had a match. None combined an incorrect primary declaration with a correct auxiliary one. Switching avoided no new directed failures and lost 330 mm across all groups. Restoring separate stitches recovered 85 mm. Geometry already uses the declaration lookup as its primary reader and asks a measured-length lookup for advice. The auxiliary information differs across sources.

## Whole drawings

| Source | Extra switches | New mixtures | Same as Minimum | Vetoed | Cut failures | T2 | Verified | Joint | F1 | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Program | 70 | 41 | 29 | 0 | 12 | 109 | 76 | 64 | .613792 | .672122 |
| Geometry | 12 | 8 | 3 | 1 | 15 | 109 | 76 | 63 | .627495 | .680259 |

The veto was a cutting failure. Directed totals after the veto reproduced both pre-veto estimates to the reported precision. No Verified, Joint or own-pass outcome changed on either source. No cutting failure was introduced versus projection. On Program, 26 were removed and T2 gained one pass. On Geometry 13 were removed. Relative to full projection, Program stitch F1 changed by +.003311 [.000283, .006625] and directed net repairs by +.148 per image [.062, .244]. Against whole-drawing Advice, Program saved an additional 1.06 mm per image [.35, 1.91], with a mean F1 change of −.001053 [−.002920, .000802]. Geometry directed net repairs fell by .022 per image [−.050, −.002] against projection. The intervals resample paired development images.

The standard checker with warnings counts 257 net repairs on Program and 180 on Geometry. The directed test counts 266 and 211. Both use the initial matched addresses and exclude unmatched joins. Remaining excess is summed beyond 3 mm on that fixed map. Drawings that fail elsewhere can still contribute.

**Decision.** The connected selector passed the development criteria. Next, hold the starting Program drawing fixed and exchange the primary and auxiliary sources of instruction. The original E1 remains frozen. A new selector requires a comparison with a lookup using comparable information before drawing a claim about generation.

## Reproduction

Use the [same inputs](second-estimate-results.md). Audit and prediction run independently after Advice. Grade only after prediction has completed. For a fresh archive omit `--published`. The plot reads only public aggregates.

```bash
"${cpu[@]}" -m experiments.structure.advice_neighbors "$val" "$addr" "$refs" "$star" --published
"${cpu[@]}" -m experiments.structure.connected_correction "$val" "$addr" "$star" --published
"${cpu[@]}" -m experiments.structure.grade_connected_correction "$val" "$addr" "$refs" "$star" --published
python -B -m paper.plot_connected_motion
```

Full receipts for 68bf7cb0, 635be1de and f23831ca respectively

```text
8fd5c291befff572b8a37f482c9c714246639bfeef6eeef5d88d870126146b2b
765e7e678873765616fea4428b12f3d82a3da938ba079d1b7b919b064e0952f4
181839236e11f95186753b8385a1cb1f5d71d8c77b6975a7c94ab04774ceebb9
```
