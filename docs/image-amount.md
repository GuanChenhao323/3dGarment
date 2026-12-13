# Does the amount decoder need a direct path from the render?

We hold the original [receiver experiment](receiver.md) drawings, edge pairs, predicted gather types and directions fixed. The [feature pooling experiment](peer-features.md) found image-dependent errors among identical generated action sequences. Here we intervene only on the new branch that bypasses action decoding. We use 500 development inputs. We made no change to the sealed main test.

## Design

Each head reads the same 392 directed endpoint features through a 64-unit layer. A parallel 32-unit layer receives 1,440 inputs. We concatenate the two linear outputs, apply SiLU, then a hidden layer of width 32 with SiLU and a bounded inverse-ratio prediction. We compare three inputs to the parallel branch.

* Endpoint repeats the standardized 392 features cyclically to fill the 1,440 positions. This is a control with no new image path. It still sees image information through the endpoints.
* Projected reads the standardized frozen quadrant projection already used by the generator.
* Cells reads local brightness, contrast and gradient features of the same render. It supplies additional low-level evidence to this head.

The number of parameters is identical. Repetition limits the rank of the endpoint branch, so parameter matching alone does not match information content or effective dimension. Standardization uses training statistics, with an SD floor of 0.01 and clipping at five standard deviations. The smoke run reuses the original full encoder and projected normalization. The digest of each ordered block of renders must match across representations. No image is newly rendered.

Training uses true action histories, gather locations and inverse ratios from the program on 10,000 designs. All arms have 55,096 targets per epoch, the same seed 1212 and the same 18 batch schedules. We minimize smooth L1 with width 0.02. We replay each autonomous action history and require the unmodified coordinates and old policies to match the archive. The previous peer graph is recomputed solely to check alignment. No affinity enters the new heads. Internally, the old grader keys single, shuffled and peers denote endpoint, cells and projected. Reports use the actual names.

Only aligned predictions are projected with the existing 10 mm movement budget. The previous-image control wraps around at the beginning and changes only the new branch. A stricter control evaluates every direct input in each group with identical generated actions and directed gather roles, keeping each recipient's own endpoints. We permute **the image once per design**, sharing the donor across its seams, and compare the observed hits and mean absolute error to the uniform permutation expectation. We use the [previous permutation test](peer-features.md) with 10,000 draws per group. The two controls evaluate requests before projection. Neither has a whole-design score. For endpoint, every donor must give identical requests.

## Reading the tables

* [Generation and projection](../reports/image_amount_500.csv) and [paired comparisons](../reports/image_amount_paired_500.csv) include every input, including rejections. The reference and joint columns are privileged linear feasibility diagnostics on the complete nonmodal subset.
* [Shifted images](../reports/image_amount_shift_500.csv) and [conditional exchanges](../reports/image_amount_exchange_500.csv) use only confirmed gather directions on originally matched edges. Other means a reference ratio different from 1.10 after rounding to five places. Request error is original donor length times absolute inverse-ratio error. Hit tolerance is 3 mm. Conditional exchanges include identity and exclude singleton groups. Error columns are in micrometres, expected hits in thousandths and probabilities in millionths.

## What improved?

There are 498 valid generations, two rejections, 8,947 initial matches and 167 complete matches. Of 964 nonmodal reference gathers among the initial matches, 711 were predicted in the right direction. Average request error and raw hits below condition on those 711. The post column counts passes on those same references after solving. Over counts violations on all initially matched seams. T2 and verified count designs out of 500.

| Head | MAE (mm) | Raw hits | Post | Over | T2 | Verified | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous independent | 19.728 | 122 | 96 | 1,317 | 158 | 102 | .7202 | .7059 |
| Endpoint | 18.666 | 132 | 102 | 1,300 | 159 | 102 | .7202 | .7030 |
| Cells | 16.001 | 118 | 100 | 1,306 | 160 | 102 | .7205 | .7079 |
| Projected | 18.155 | 132 | 109 | 1,303 | 158 | 102 | .7203 | .7074 |

The direct branches carry information. Replacing the cells with the preceding image increased MAE to 30.219 mm and reduced hits to 64. For the projected branch the corresponding figures were 30.601 mm and 74. This shift may introduce images with very different structures.

The stricter exchange involved 217 nonmodal requests on 59 recipients among 83 sources in 30 groups. For cells, aligned MAE was 16.703 mm against an exchange expectation of 21.071 mm (two-sided permutation p = .0017). For projected features it was 17.397 versus 24.700 mm (p = .0001). Hits were 29 versus 28.4 (p = .943) and 41 versus 37.322 (p = .612), respectively. Endpoint gave 38 hits and 18.621 mm under every exchange. These are exploratory, unadjusted tests on a repeatedly examined development set. Conditional dependence on a direct branch does not prove that the action states have irreversibly lost that information.

No head changed a single whole-design verification relative to the previous independent predictor. The cells arm gained two T2 passes. One remained incompletely matched, while the other retained five violations under the original correspondence. All heads verified zero of 57 completely matched designs with nonmodal gathers. Only one of those 57 admitted the combined reference and predicted conditions under each head's linear feasibility check. Of the 398 failed baseline designs, 333 lacked a complete initial correspondence, including the two rejected inputs. Just four of the 111 unseen structures verified.

Retain the old independent baseline. Better mean error alone did not improve strict success. We return to generation of panel boundaries and edge positions while keeping the executable rule and solver comparison fixed.

## Can panel sequences be reused without restricting the set of outlines?

The [assignment study](joint-assignment.md) recovered 46 of 62 new oriented orders when given reference edge classes. In contrast, most generated sequences placed the wrong classes. We measured how much of the required class sequence would fit a shorter encoding. This is a reference-side capacity check. No image is decoded in this check.

We remove all pointer values and opening attributes. Each panel becomes an ordered word over free edges, openings and closures. We preserve source panel order and origin, with no rotation, reversal or renaming optimization. We count exact words in 10,000 training designs. A retained word takes one symbol. Other panels spell out each edge followed by a delimiter. A final stop ends the sequence. We check expansion against the uncompressed class sequence on every training and development example at all three frequency thresholds. The stop after a complete word or a literal panel differs from the original encoding, where the last panel delimiter doubles as a stop.

The [coverage table](../reports/panel_words_500.csv) counts designs where every panel is retained, every adjacent pair occurs in training, every panel occurs at the required number of live seams, and the complete sequence occurs. The last three statistics always use the full training inventory. They are independent tests. An identical count of live seams does not establish identical partners. Whole-sequence matches can still have novel graphs because the sequence has lost partners and flips.

With all 937 training words, 499 of 500 designs can be expressed using only retained words. The other design requires four literal panels. The 62 designs with a new oriented order include 61 with all words, 55 with all live-count interfaces, 50 with all adjacent pairs and nine with the full class sequence. Raising the minimum frequency to five reduces complete word coverage in this subset to 50. At 20 occurrences it falls to 37. The mixed encoding keeps all 62 representable in every setting. With the full vocabulary, training length falls from 843,748 to 119,440 symbols and development length from 40,124 to 5,635. This is sequence length, not a bit rate or a runtime measurement.

These numbers motivate testing a panel decoder with literal edge generation, paired with the existing global assignment. A strict dictionary would discard possible new panels. Training on only dictionary tokens would also leave the literal path unsupervised. Expose literal encodings during training and count all rejections. Compare against edgewise prediction at the same image inputs, model capacity and update budget. Evaluate exact topology and oriented order on all designs, including unseen structures, before drawing conclusions about sewing consistency. No group here certifies coverage outside the drafting library.

## Reproduction

Use the environment, frozen feature paths and development archives described in [feature pooling](peer-features.md). Set CELL to the original 1,440-dimensional cell feature directory from the same ordered renders. Set ADDRESS to the [address audit](panel-counts.md) output of audit_prefix_addresses.py and V to a new directory under the server home. The head and full runs use different directories because the set of potential donors grows. Only the head for the full training schedule is compared against the first eight full predictions.

```bash
set -e
for m in small full; do
  flag=""
  if test "$m" = small; then flag=--small; fi
  "${py[@]}" scripts/train_image_amount.py "${args[@]}" "$CELL" "$V/$m" $flag
done
for s in small head full; do
  m=full
  flag=--first
  if test "$s" = small; then m=small; fi
  if test "$s" = full; then flag=""; fi
  "${py[@]}" scripts/predict_image_amount.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$B" "$J/full/fit" "$CELL" "$V/$m" "$V/pred/$s" --workers 2 $flag
  "${py[@]}" scripts/grade_image_amount.py "$PAIR" "$REF" "$B" "$G" "$J/full/draw" "$V/pred/$s" "$V/grade/$s" --workers 3 $flag
done
"${py[@]}" scripts/audit_panel_words.py "${args[1]}" "$PAIR" "$ADDRESS" "$V/words/small" --first
"${py[@]}" scripts/audit_panel_words.py "${args[1]}" "$PAIR" "$ADDRESS" "$V/words/full"
```

Only aggregate numbers leave the server. Private case indices correspond to the original development order. The panel vocabulary smoke check uses 128 training and eight development designs.

The [panel sequence experiment](panel-sequence.md) tests this encoding in autonomous prediction and traces errors from edge placement through final candidate selection.
