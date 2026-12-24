# S211. Predict one size for a seam and let the instruction set its ratio

[S210](pair-magnitude-results.md) showed that knowing each seam's scale can improve placement given correct directions. The image-only question is harder. Does estimating a symmetric size across the two partners help more than estimating their individual lengths when the instructions can be wrong?

## Frozen drawing and new estimator

Use the original image encoder, Joint plan, Free vector predictor and Separate rules. Keep all four endpoints, partners, donor choices, curves and unsewn vectors fixed as inputs to the two closure steps. No target action or measurement at inference. The head reads the first 98 features at each endpoint (hidden state and predicted coordinates) and the two unconstrained Free arc lengths in asinh units of 120 mm. The same 394 → 64 → 1 SiLU network evaluates both orders of each pair. Its last layer starts at zero. Each output is a log correction bounded by log 2 using tanh. Call the raw lengths a,b and the corrections u,v.

* **Pair** predicts hypot(a,b) exp((u+v)/2). Train on the target pair norm with both prediction and target divided by √2.
* **Side** predicts a exp(u), b exp(v). Train against the two individual lengths and take their norm for inference. This control has the same weights at initialization, same parameter count, same inputs and same number of updates. Neither method can replace a predicted ratio.
* **Original** uses the norm from the original orthogonal projection. Also evaluate **Raw** using hypot(a,b) with no learned corrections. Raw isolates the effect of removing the projection's shortening of the norm.

For the three replacements, multiply the unit vector of the original projected goal by the requested norm. Apply the original closure updates. Keep every failed design. Save vector goals, drawings and pre-projection outcomes. No final vertex repair in this comparison.

## Training and validation

Use the existing 128-image two-epoch pilot then the full 10,000 training designs, 18 epochs in the archived Free order. Freeze Free and use the same cached training paths, including their teacher-forced action histories. Supervise only from the training curves. Minimize mean smooth L1 in units of 120 mm with beta 0.1. AdamW with learning rate 0.003, weight decay 0.01, gradient clipping at 1 and cosine decay to 0.0003. Check all 3,971 and 301,662 stitches per epoch respectively. Retain only final weights. Check exchange symmetry and pilot weight replay. Train and evaluate on a single low priority CPU thread.

Seal the first eight then all 500 development images before opening targets. Reproduce Original exactly. Score on the S206 signed map. The 199 incompatible plans fail all endpoints. Report cut, reference residuals within 3 mm, rigid sewn endpoint RMS within 20 mm, their conjunction, median RMS on compatible plans and per-image mean absolute seam norm error in mm. Report paired count differences with 95% intervals by image and signed order, seed 1212, 10,000 resamples. Retain the S210 subsets of 296 separated, 111 unseen contours and 42 novel graphs. Use the 296 as a diagnostic for how often a mistaken command limits an improved length estimate.

Advance Pair to final projection and independent geometric scoring only if on all 500 it gains combined passes over Original and Raw, matches or exceeds Side on combined passes, improves location passes and median per-image norm error over all three, and preserves at least the Original cut count. Count invalid estimates or rejected drawings as failures and infinite errors on eligible plans. If the check fails, distinguish lack of improvement in estimated norms from loss of accuracy during closure and errors in the frozen instructions. This screen cannot establish a generation gain on the held-out test.
