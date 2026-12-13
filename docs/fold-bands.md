# Which image details help estimate a gathering ratio?

The [source trace](declaration-trace.md) attributed 43 complete but failing designs entirely to gather amounts. Earlier [within-program exchanges](assignment-intent.md) found an association between images and target amounts. Here we ask a narrower question. With image-conditioned actions, directions and vectors fixed, does preserving local intensity variation improve measurement enough for the 3 mm requirement?

## Controlled inputs

We used the existing 10,000 training and 500 validation front views. The [extractor](../scripts/pool_fold_bands.py) checks the byte hashes of ordered render blocks against the frozen image archive. After white compositing, grayscale conversion and box resizing to 256² we pool mean darkness on a 32² grid. For each of four resolutions (32, 64, 128, 256), we compute absolute horizontal and vertical second differences with replicated border values and average each into the same grid. We take square roots, store the nine channels as float16 on the server, standardize each channel using training statistics, and clip standardized values to ±5. These measurements respond to shading, silhouettes and other image edges. They do not identify a physical fold by themselves.

Two [models](../scripts/train_fold_bands.py) share architecture, initial parameters, image order, losses and training budget. Coarse masks the six derivative channels above 32² after standardization. Multi uses all channels. Three convolutional layers with group normalization and SiLU produce an 8² spatial grid. A four-head query from the 392 directed endpoint features reads the grid with position coordinates. The fused output predicts a distribution over 257 inverse ratios. Training uses program actions and the correct donor side. For each of 18 epochs both models train on 55,096 gathers, skipping the same batches without gathers. A 128-image, two-epoch pilot used 788 per epoch. The loss is interpolated target cross entropy plus ten times the mean squared cumulative probability error. The seed is 1212.

At inference, the [drawing script](../scripts/draw_fold_bands.py) replays the frozen Separate output including the role probabilities and conditional bins before replacing predicted amounts with the new lower medians. Only predicted gathers are changed. Shift uses the Multi weights and replaces only the six detail channels with those from the preceding validation image, wrapping around. Endpoint states and low-resolution inputs still come from the intended image. This tests dependence on detail under an artificial mismatch. The reference Separate head uses a different architecture, grid and objective. Multi versus Coarse is the matched training comparison.

We froze the 500 drawings before using reference actions for the diagnostic below. The independent [grader](../scripts/grade_fold_bands.py) rematches each generated arm. The same 10 mm final solve bound applies from each arm's closed coordinates. The shared unclosed vectors do not imply a common displacement bound across the closure step.

## Matched information tests

We report two distinct exchanges. Within each group we permute complete image assignments together across all stitches, keeping the target lengths and ratios fixed. Expected values average over every source in the group including self. Two-sided permutation probabilities compare absolute deviations from that expectation using 10,000 draws, seed 1212 and a plus-one correction. These are exploratory tests on a repeatedly inspected split. Exchangeability within a group is an assumption. Changing other visual attributes may contribute to the effect.

**Supplied program.** We use identical reference actions, edge orders, flips, roles and directions as the group key. We score the requested receiver length using the reference donor length. The [table](../reports/fold_known_exchange.csv) covers 228 gathers across 21 groups. Among the 164 nonmodal observations in 15 groups (41 designs), the Multi median hits 41, compared with 30 for Coarse. The following rows use Multi throughout. The last column gives the permutation probability for absolute error.

| Exchanged input | Expected hits | Expected mean absolute error (mm) | p |
|---|---:|---:|---:|
| None, aligned | 41 | 18.400 | — |
| Six detail channels | 24.700 | 24.994 | .0008 |
| Three coarse channels | 34.967 | 20.243 | .0184 |
| Direct image branch | 25.400 | 26.050 | .0004 |
| Endpoint branch | 31.967 | 25.953 | .0017 |
| Both branches together | 21.900 | 33.593 | .0001 |

This experiment distinguishes image association in each pathway from the ability to choose the right stitch and donor autonomously. The fine-channel hit comparison gives p = .0022.

**Generated program.** We grouped 327 designs with predicted gathers by generated action sequence and predicted role and direction at every position. There were 249 keys, of which 32 repeated across 110 designs. We exchange whole predicted amount vectors within these groups. Only independently matched reference gathers with the correct predicted donor contribute to the score. A design can supply a prediction even if it has no eligible target. We use the frozen Separate final donor for all four arms. The [generated exchange](../reports/fold_drawn_exchange.csv) covers 293 gathers. Its nonmodal subset has 219 gathers on 55 target designs, with 72 source designs in 25 groups. Multi hits 46 against a permutation expectation of 33.217 (p = .0346). Coarse hits 44 against 30.367. Separate hits 40 against 31.733. The supplied-program and generated-program denominators differ.

## Do the gains survive solving?

The [transfer table](../reports/fold_transfer.csv) follows all 879 correctly directed matched gathers on the original Separate addresses. We show the 760 nonmodal gathers (reference ratio different from 1.10) in 179 designs. Request uses the common Separate donor multiplied by absolute inverse-ratio error. Closed and solved measure the actual donor and receiver under the independent reference declaration, before and after final projection.

| Method | Request hits | Closed hits | Solved hits | Solved mean absolute error (mm) | Solved hits on unseen graphs / 184 |
|---|---:|---:|---:|---:|---:|
| Separate | 157 | 156 | 157 | 18.691 | 39 |
| Coarse | 152 | 150 | 149 | 16.965 | 41 |
| Multi | 156 | 151 | 154 | 16.930 | 31 |
| Shift | 100 | 101 | 101 | 23.075 | 30 |

The [paired effects](../reports/fold_transfer_pairs.csv) resample contributing designs 10,000 times with replacement, preserving all eligible seams and recomputing seam-weighted estimates. Multi gained 62 solved hits and lost 57 relative to Coarse (+0.66 percentage points, 95% percentile interval −4.05 to +5.51). Mean error changed by −0.035 mm (−1.297 to +1.273). Against Shift the mean error changed by −6.144 mm (−8.403 to −3.870). Against Separate, Multi reduced mean error by 1.761 mm but gained 72 hits and lost 75. The sensitivity to swapping detail channels therefore gives stronger evidence of reliance than of improvement over a trained coarse model. These conditional counts cannot measure failures to generate the required seam.

## Independent whole-garment evaluation

The [500-design comparison](../reports/fold_bands_500.csv) counts all 15 rejected generations as failures and includes zeros for their shape and pairing metrics. Verified requires T2, complete initial correspondence, directed tolerance, a valid cut and stable correspondence after independent rematching. The exact column also requires the reference contour graph. The last column holds all 9,015 original Separate seam addresses fixed.

| Method | Complete | Verified | Exact and verified | T2 | IoU | Pair F1 | Fixed errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate | 183 | 111 | 78 | 179 | .7012 | .7127 | 969 |
| Coarse | 183 | 112 | 79 | 180 | .7013 | .7178 | 979 |
| Multi | 183 | 112 | 78 | 180 | .7013 | .7147 | 977 |
| Shift | 178 | 110 | 77 | 178 | .7013 | .7113 | 1,029 |

[Paired results](../reports/fold_bands_pairs.csv) show two gains and two losses for Multi versus Coarse. Relative to Separate, Multi gains two designs and loses one (+0.2 percentage points, 95% paired bootstrap interval −0.4 to +0.8). Coarse gains one with no losses. Both gains for Multi are on complete designs with one and seven original violations respectively. Its loss adds one violation. All four models verify four of the 111 unseen graphs. Among 303 designs containing nonmodal gathers, Separate, Coarse, Multi and Shift verify one, two, two and zero respectively. Only one Multi verification in that subset also recovers the exact graph.

We retain Separate. Improvements over the shifted control show that aligned image details matter to the trained readout. They do not show that the extra channels improve the matched model or that a single view determines the amount. Coarse and Multi both miss more of the 760 nonmodal requests after solving than the original baseline. Missing and reversed roles are excluded from those 760, so even perfect predictions there could not resolve every failure. We used one training seed and did not open the 2,000-input main comparison.

## Reproduction

Use the archives and shell variables from [signed feed](signed-feed.md#reproduction), including the image generator, vector weights and scoring records. CELL denotes the original paired cell archive used for [spatial ratio](spatial-ratio.md). Set Y to a fresh directory under the server home. The trained readouts run on CPU with one math thread. The two diagnostic exchanges require the complete blind drawing archive. No image, descriptor, label, individual prediction or weight is published.

```bash
set -e
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/pool_fold_bands.py "$PAIR" "$CELL" "$Y/bands"
"${py[@]}" scripts/train_fold_bands.py "${args[@]}" "$Y/bands" "$Y/small" --small
"${py[@]}" scripts/train_fold_bands.py "${args[@]}" "$Y/bands" "$Y/full"
run_both scripts/draw_fold_bands.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F/draw" "$F/full" "$Y/bands" "$Y/full" "$Y/draw" --workers 3
run_both scripts/grade_fold_bands.py "$PAIR" "$REF" "$Y/draw" "$F/draw" "$H/grade" "$F/grade" "$Y/grade" --workers 4
run_both scripts/exchange_fold_bands.py "${args[@]}" "$Y/bands" "$Y/full" "$Y/draw" "$PAIR" "$Y/known"
run_both scripts/exchange_drawn_amounts.py "$P" "$Y/draw" "$F/draw" "$H/grade" "$F/grade" "$Y/drawn"
run_both scripts/measure_fold_transfer.py "$Y/drawn" "$Y/draw" "$F/draw" "$F/grade" "$Y/transfer"
"${py[@]}" -m pytest -q -p no:cacheprovider tests/test_fold_bands.py tests/test_fold_exchange.py tests/test_fold_tables.py
```
