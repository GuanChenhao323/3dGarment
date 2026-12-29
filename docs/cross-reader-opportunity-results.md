# S269. Most of the net command gain occurs on partially matched drawings

[Protocol](cross-reader-opportunity.md) · [Analysis](../experiments/structure/cross_reader_opportunity.py) · [Counts](../reports/cross_opportunity_counts.csv) · [Effects](../reports/cross_opportunity_effects.csv) · [Selection bounds](../reports/cross_opportunity_bounds.csv)

We compared the image reader with the training lookup at the same generated stitch addresses. The reference assignment was established on the raw drawing. It never changes between readers. The match is complete only if every generated and every reference stitch is covered. The outcomes below use the original images and both saved layouts from the [crossed comparison](crossed-readers.md).

![Net instruction changes split by initial geometric correspondence](../paper/crossed_gains.svg)

## The difference between a correct stitch and a correct program

On Height, 147 of 190 net additional correct commands (77.4%) came from the 311 partial maps. On Marginal this was 122 of 150 (81.3%) on 307 partial maps. Improvements on these drawings help individual seams but leave at least one unmatched address. In total the Height drawings had 3,908 unmatched generated stitches and 4,170 missing reference stitches. Marginal had 3,930 and 4,151 respectively.

On Height the 43 net additional hits on complete drawings contributed 0.086 hits per input over all 500 images (95% grouped interval 0.004 to 0.176). The corresponding 28 on Marginal contributed 0.056 (−0.028 to 0.142). These intervals retain zeros outside the relevant stratum and resample whole reference contours. The positive net counts here are concentrated on ease, with 56 extra hits on Height and 45 on Marginal. Equal-length hits fell by 19 and 33. On the 111 unfamiliar contours the complete-map contributions were **−3 and −12** despite positive overall changes of 70 and 48. Only seven unfamiliar designs per layout had a complete map.

## A selector can do little with these candidates

Given the answers, choose all commands from one reader per garment, independently per unordered pair of generated panels, or independently per stitch. Each relaxation contains the preceding choices. We require one common reader within each block. These are upper bounds at this assignment. The second set of columns additionally requires verification of the fixed lookup projection and fulfillment of the selected requests there.

| Layout | Map complete | Lookup | Image | Garment | Pair | Stitch | Fixed joint lookup | Fixed joint image | Fixed joint stitch bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 189 | 92 | 96 | 97 | 97 | 97 | 74 | 76 | 76 |
| Marginal | 193 | 93 | 97 | 97 | 97 | 97 | 77 | 79 | 79 |

The 92 residual Height failures include 20 with only type or donor errors, 55 with only numerical errors and 17 with both. On Marginal the 96 failures split into 25, 52 and 19. A numerical error here means neither reader met the target at 3 mm but at least one supplied the correct operation and donor. Even at the individual stitch limit the only complete map on a new graph failed under each layout.

The [selector criterion](../reports/cross_opportunity_gate.csv) fails on both layouts. Keep the image and lookup arms as controls. A better score needs genuinely new command candidates or improved initial correspondence. Joint compatibility here only describes the coordinates obtained under lookup. Executing a different set could change its geometric score.

## Reproduction

After the [blind drawings and attachment pass](crossed-reader-replay.md), use the private server environment from [S264](gather-response-results.md#reproduction). Append `--published` to the full command for a sealed run. The analysis reads no new projection outcomes. All decisions and bit masks remain on the server.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_cross_reader_masks.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.cross_reader_opportunity "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.cross_reader_opportunity "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.cross_reader_opportunity "$star" "$paired" "$refs" --full
sha256sum "$star/cross_reader_opportunity"/{first,all}/done.json
python -B -m experiments.structure.plot_crossed_gains
```

Protocol `599f4b13`, analysis `5d645d0e`, initial eight `24e5ec8345092a63`, all 500 `4f31a91955eaefe5`. Check `tests/test_cross_opportunity_reports.py` against the prior drawing and attachment tables. The `role`, `amount` and `mixed` columns in the bound table always describe reference-command failures. They repeat on the fixed joint rows.
