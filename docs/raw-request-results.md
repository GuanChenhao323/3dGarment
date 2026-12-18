# Can the generated drawing supply missing instructions?

The raw curves sometimes suggest the right missing value. Their contribution to whole-program coverage tied a small set of fixed values. We stopped before training a selector.

## What the two readers miss

We held the [Program drawings](paired8-results.md) and initial stitch matches fixed. Of 500 development images, 32 were rejected and only 126 gave complete matches. Every reported recovery requires that initial match. A correct candidate must agree on type, donor and the [3 mm amount criterion](rule-recovery.md). The reference can choose separately at every stitch. This gives an optimistic count of available answers, with no guarantee that a model could pick them.

| Available candidates | Type missing | Donor missing | Amount missing | Fully covered / 500 |
| --- | ---: | ---: | ---: | ---: |
| Emitted | 24 | 6 | 29 | 67 |
| Procedure | 39 | 4 | 19 | 64 |
| Either | 21 | 7 | 27 | 71 |
| Either plus amounts read at nominated roles | 21 | 7 | 25 | 73 |
| Either plus a full length-based instruction | 16 | 7 | 28 | 75 |
| Both additions | 16 | 7 | 27 | 76 |

The three failure columns partition the remaining complete designs. We check missing types anywhere first, then donors, then amounts. Fixing a missing type can expose an amount error. The [per-stitch table](../reports/raw_request_seams.csv) counts all 7,632 matched requests, including 5,778 on incomplete designs. Of 167 matched nonmodal gathers on complete designs, the two readers together supplied 24 correct instructions. Adding both measurements at repeated addresses raised this to 34. The common 1.1 gather had 54 of 55 available before and after.

## Checking the additional solutions

The [first comparison](raw-request-support.md) restricted both measurement sources to addresses with another prediction sharing the same edge identifiers, panel edge counts, stitch flag and predicted roles. Using the drawing's own lengths still covered 76 designs. Rotating the length pairs by one position within each group covered 73. The respective gains over 71 overlapped on one design.

We [executed](raw-request-execution.md) the first correct candidate at each address on the six newly covered designs. All five additions from aligned measurements passed independent verification, self-compliance and the extra fixed-amount check within the original 10 mm budget. Two needed only equality beyond the readers. Three used new numbers on eight ease seams and one gather in total. The original Procedure solution already verified all five designs geometrically. The new result concerns recovering the requested program. Of two additions under rotation, only the shared equality case reached joint success. The other case obeyed its own instructions and failed the independent residual check.

## How much is specific to the drawing?

The [stronger comparison](raw-request-controls.md) offered equality everywhere. This raised the baseline from 71 to 75. We then compared additional candidates on repeated addresses.

| Additional source | Full recovery / 500 | Gain over 75 |
| --- | ---: | ---: |
| Same drawing | 78 | 3 |
| Ease .05 and gather 1.1 in either direction | 78 | 3 |
| One-position shift | 76 | 1 |
| 9,999 nonzero group rotations, mean | 76.004 | 1.004 |
| Independent choice of another source per seam | 80 | 5 |

The fixed candidates and aligned measurements each covered two designs missed by the other. The central 95% of rotation counts ranged from 75 to 78. Of 9,999 rotations, 362 reached or exceeded 78. Even the three selected numerical cases could each be covered by choosing other sources independently for their missing stitches. A single constant menu covered one of those three. Selection on prior success makes the three cases unsuitable for estimating a population effect.

The aligned count equaled both the fixed control and the upper rotation percentile. It exceeded neither threshold required for training. Rotating independently by address changes the correlation between seams on one garment. The frequency of high counts is descriptive. It is not a garment-level significance test. These comparisons leave open other uses of curve shape, conditioning on design evidence, or richer learned candidates.

[Design coverage](../reports/raw_request_designs.csv) · [Projection](../reports/raw_request_execution.csv) · [Controls](../reports/raw_request_controls.csv) · [Rotation counts](../reports/raw_request_rotations.csv)

## Reproduction

Use the [sealed development setup](ease-endpoint-results.md) and the source audit. Each command checks the previous archive. Run the scripts in this order. The first and last pilot use ranks 1–8 and 113–120 with the full prediction pool. The middle pilot uses the earliest gain in each arm. See the [dated log](../reports/daily/2026-12-18.md) for receipts.

```bash
for script in raw_request_support raw_request_execution raw_request_controls; do
    for flag in --first "" --published; do
        nice -n19 "$py" -B "scripts/$script.py" "$star" "$validation" "$addresses" "$refs" ${flag}
    done
done
```
