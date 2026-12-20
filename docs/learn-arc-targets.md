# Learn the two directed arc targets on generated panel pairs

The [factor check](gather-arc-factors.md) gave 6 robust top-ten hits after correcting the ratio, 3 after correcting size, and 15 after correcting both. Neither partial intervention won by five. The first-hit comparison favored ratio 3 to 2. Correcting half the log-ratio error improved direct recovery by one under the universal criterion and two under the existential one. Test a loss on the whole allowed interval, alongside size prediction.

## Prediction contract

Freeze Geometry drawings and their Shape roles, Contour ease and generated pair grouping. Train a second stage to generate a nominal pair of total arc lengths for each directed gather group. Its outputs are a predicted geometric mean and a multiplier. The two nominal lengths are the mean times and divided by the square root of that multiplier. Only the multiplier is used as a sewing instruction. Do not impose absolute size as a new sewing constraint. Hold geometry and pairing fixed during the recovery check. This is an additional supervised head, with no change to the 8B model itself.

Use the existing 10,000 training programs, one observation per directed group. Include normalized image features, mean sender and receiver Shape input channels per group, and log(1 + contact count). The channels record unsigned panel size in edge counts, seam context, edge primitive, relative chord and unit direction, normalized midpoint and aspect. Exclude panel name embeddings, absolute lengths, measured pair ratio and all input multiplier fields. Use declared training directions. At inference use only predicted directions. Use no validation reference during fitting or prediction.

## Objectives and controls

Use the same image projection, two hidden layers of width 96, shared log-size loss, multiplier grid and optimizer for all objectives. Form 513 log-spaced actions from 1.1 to 3, adding training multipliers only if their allowed intervals would be empty. The 3 mm interval is based on the longest training receiving arc in the group. Evaluate three readouts.

- Regression minimizes smooth L1 on the mean log multiplier, using a predicted distribution on the grid and decoding that same mean.
- Point minimizes cross entropy at the closest log action, then takes the mode.
- Interval minimizes negative log probability of the complete set of allowed grid actions, then takes the mode. Also train an identical Interval predictor without image features, and run Interval with the image shifted by 250 ranks.

Use smooth L1 with beta 0.1 for log size and beta 0.03 for log multiplier. Weight the regression multiplier loss by 10 and classification losses by one. Train from the same seed 1212 for 16 epochs in the same batches of 256 groups with AdamW and cosine decay from 0.003 to 0.0003. Test the first 128 training designs for two epochs and eight development inputs first. Reuse the published training group bank to verify extraction and ensure zero overlap of design IDs. Keep predictions sealed before scoring.

## Decision

Retain all 500 designs, including rejections, with a separate nonmodal subset of 303. Verify all Contour endpoints. Score each predictor on the same consistent correspondence and full boundary tests, with correct directed groups on 132 eligible designs. Report paired 95% intervals from 10,000 design resamples at seed 1212. Compare to Contour and the prior image ridge reader on these exact drawings. Measure generated and predicted size, log-ratio and two-sided log-length errors under the same admissible assignments as a diagnostic. Average per group, then over complete assignments, then per design with eligible gathers. Count retained and new correct programs.

Advance Interval to executing a solver only if it gains at least five whole sewn programs over Contour, does not reduce full boundary successes and beats regression, point, prior image ridge, shifted and no-image controls in nonmodal sewn successes. If the head improves length error without program recovery, measure the fraction of designs for which every predicted group falls within tolerance before considering a finer grid. Do not select hyperparameters on this comparison.
