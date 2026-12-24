# S215. Learn a continuous multiplier inside the available interval

[S214](conditional-amount-coverage-results.md) showed a gap between choosing and interpolating existing estimates. Test an interpolation learned from the training split. The goal is to increase complete gather programs within the 296 separated images while preserving the full 500 result. The oracle gains are excluded from all fitting and model selection.

## Training inputs

Freeze the original vector and signed feed heads. Within the 10,000 training designs use indices divisible by five (zero based) to fit the mixer and the other 8,000 to build the two S213 local regressions. Apply the same rule to 128 training images first. This separation concerns the neighbor bank. The backbone has already seen all training images. Training prefixes use target actions. For fitting, retain only target gathers on which Separate predicts a gather on the correct side. The mixer is applied to every predicted gather at inference, including false positives. Neither the predicted roles nor the donor sides can change.

Use the S213 descriptors, normalizers and candidate rules. For the calibration queries exclude the entire design and the rest of the calibration fold from the neighbor bank. Estimate the ordered vector Original, Fixed, Lookup, Geometry, Cells, Projected. Also run the same procedure with the first four entries only. Both branches use identical addresses, nonvisual values and indices. The input to the mixer consists of log ratios, asinh of each raw donor and receiving length in 120 mm units and the number of distinct neighbors divided by 64. Reference receiver lengths derived from training curves affect the loss only. At validation reuse both sealed S213 archives with their full training banks and no target information.

## Matched losses

Each mixer is a two-layer network with 32 SiLU hidden units, zero final weights and initial logit 2 for Original, 0 for the other sources. Use softmax weights and average the six (or four) ratios in linear units. This guarantees membership in the tested interval. For a predicted value v, training multiplier r and training receiver y in mm, use signed error e = (v − r)y/r.

* Mean minimizes smooth L1 of e/30 with beta 0.1.
* Tolerance minimizes the negative mean of exp(−e²/(2s²)). Use s decreasing geometrically from 30 to 3 mm across the schedule. The final scale is the test tolerance. The objective is smooth and does not guarantee a 3 mm hit.

Train both losses with and without the two direct visual estimates. Use the same initialization per width, seed 1212, order, shuffled batches of 128 predicted gathers, AdamW at 0.003 with weight decay 0.01, gradient clipping at 1 and cosine decay to 0.0003. Run two epochs in the pilot and 24 epochs for the full fit. Keep the last weights only. Verify exact replay of the pilot.

## Scoring

Reuse S213's signed addresses, 3 mm instruction check and full denominators. Require exact baseline replay. Include Original and the uniform average of all six sources as additional controls. Report the same four populations, 70-design errors and paired gains/losses with image and target-order 95% intervals using seed 1212 and 10,000 draws. Count the 13 S212 gains only for post-fit diagnosis. No reference may choose the interpolated value or input source.

Advance the six-input Tolerance mixer to a construction test only if it recovers at least five complete gather programs on the 296, strictly beats Original, the uniform average and both Mean models there, matches or exceeds four-input Tolerance there and achieves at least 144 on the full 500. Attribute benefit to adding the direct visual estimates only if the six-input mixer strictly beats the four-input Tolerance control in the separated group without losing total programs. Failure leaves the previous model unchanged.
