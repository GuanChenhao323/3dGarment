# When correct sewing instructions still lose to a measured ratio

[Initial protocol](verified-edits.md) · [Arc retry protocol](release-arc-pins.md) · [Parent counts](../reports/verified_edit_parents.csv) · [Operation errors](../reports/verified_edit_errors.csv)

The signed Vector check accepted 111 of 500 generated designs. All 111 obeyed their own commands at the solved coordinates. Only 87 recovered all independent declarations. In the remaining 24 designs, 92 of the 1,914 verified stitches across the cohort had an incorrect instruction. All involved ease. The model assigned ease to 32 plain seams, missed four allowances, reversed 30 donors and missed the permitted upper limit by more than the rule tolerance in 26 cases. These are disjoint stitch counts. The corresponding design counts overlap.

## Pinning an edge

Each stitch supplied four changes from the same solved coordinates, ±6 mm separately on each end. We kept a 10 mm L1 budget per vertex for each edit. Every pass requires the requested length change, a valid cut and every independent seam within 3 mm at its frozen address. Failure to pin counts against each method. The measurements below are conditional on original verification. They do not measure generation, post-edit correspondence or fit. Interpreting a small directed excess as a permitted interval is a [modelling assumption](ease-semantics-results.md).

The [first pass](../reports/verified_edit_inputs.csv) froze every endpoint touching a circular arc. Of 7,656 requests on the 111 designs, 588 stopped at this step. They included 340 arc edits and 248 edits of straight edges with protected endpoints. We [retried only these requests](../reports/arc_pin_inputs.csv) by preserving the sweep and scaling each incident arc radius with its chord. All 588 could then be pinned. On those retries, Attached reached the independent target 557 times. Another seam failed on 96 attempts, including four that also missed the target. That left 465 whole-garment passes. The other 7,068 trials retained their original coordinates and outcomes. The endpoint budget places no separate limit on interior arc motion.

| Response on the opposite edge | First passes | First mean | Passes after retries | Mean after retries |
|---|---:|---:|---:|---:|
| Hold | 487 | 6.03% | 536 | 6.81% |
| Equal | 6,251 | 80.15% | 6,739 | 90.41% |
| Ratio | 6,477 | 82.91% | 6,966 | 93.24% |
| Bare | 6,459 | 82.78% | 6,947 | 93.04% |
| Attached | 6,355 | 81.47% | 6,820 | 91.53% |
| Reference diagnostic | 6,406 | 81.98% | 6,899 | 92.37% |

[First responses](../reports/verified_edit_responses.csv) · [Retry and combined responses](../reports/arc_pin_responses.csv). Counts use individual edits. Means give the same weight to each contributing design. Bare executes the predicted gathers and uses equality elsewhere. Attached also uses predicted ease, moving to the nearest length inside the allowed interval. Ratio transports the measured proportion. The reference diagnostic uses independent instructions with the same nearest-length response. Its inputs are unavailable at inference.

## Why the operating point matters

On 368 edits of incorrectly declared seams, the reference diagnostic gained 51 passes without a loss against Attached before retries. Equality also gained 51. After retries, the reference diagnostic passed 249 against 170 for Attached, 244 for equality and 244 for Ratio. The 79 recovered passes comprised 28 erroneous allowances on plain seams, 28 reversed donors and 23 incorrect limits. Correcting four omitted allowances added none. Across the 24 affected designs, the mean reference advantage over Attached reached 16.52 percentage points (paired 95% interval 10.14 to 23.36).

On the 7,288 edits of correctly declared seams after retries, Attached and the reference diagnostic each passed 6,650. Ratio passed 6,722. Attached did slightly better on the edited seam alone (7,087 versus 7,081), but damaged another seam more often (437 versus 361). Across all 111 designs Ratio beat Attached by 1.71 points (1.14 to 2.32). These are exploratory intervals from 10,000 paired resamples of designs. Related contour families may recur. The global edit comparison favors carrying the starting proportion on these already feasible designs. A better allowance estimate alone cannot fix the observed neighbor damage under the nearest-length response.

## Three Soft additions

The [Soft intervention](soft-veto-results.md) added three verified designs in one contour family. Their 18 seams contained two missed allowances, two reversed donors and one incorrect amount. Of 72 edits, 36 could initially be pinned. Attached, Equal, Ratio and the reference diagnostic each passed 27. Releasing the other 12 arc and 24 straight-edge pins raised the totals to 54, 57, 55 and 57 respectively. The three extra reference successes over Attached came from two direction corrections and one amount correction. These designs illustrate a mechanism. They carry little information about transfer to new topologies.

Retain the original generator. Keep Ratio as a mandatory comparison when measuring edits on already feasible garments. Preserve the arc retry as a separate edit option. For further generation experiments prioritize the unresolved drawing and pairing failures. Replacing an edit action cannot raise initial signed verification.

## Reproduction

Use the private S133 study root and frozen cohort. Run the four modules in order with the repository, scripts and GarmentCode on the Python path. Each writes the first eight ranks, repeats those ranks and seals all 500. Append `--published` to check an existing archive against the tracked aggregate tables. Individual addresses, movements, input identities and labels remain on the server.

```sh
python -B experiments/structure/draw_verified_edits.py "$star"
python -B experiments/structure/grade_verified_edits.py "$star" "$paired" "$refs"
python -B experiments/structure/draw_arc_pins.py "$star"
python -B experiments/structure/grade_arc_pins.py "$star" "$paired" "$refs"
```

| Stage | Code | Full receipt SHA-256 |
|---|---|---|
| S135 | 1d100aa1 | e09881a440dc71018c4c927ff538aedc041e1ddef86920e9581b6c7109974fec |
| S136 | 630bf93b | 2f8d0ae736668cac8e6298e06681c7523b77e47a99ecf827d018c2fa02f423fb |
| S137 | d5e0f2d4 | 0f2a1eb2cc12f096110c7665ba7644ba80a6056fe145ad1f1129b7e923310643 |
| S138 | c9334f3b | eea600e90968d77378169c29691f24a070245df79b9f89b67670d4294e5b6a29 |
