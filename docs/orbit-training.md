# Paired training comparison of orbit margins

## Why run it

The [fixed gradient screen](orbit-margin.md) passed its predeclared threshold of seven material changes against each control. With 128 training garments (1,468 panels), Adaptive changed 25 total gradient directions vs Graph and 15 vs Flat at cosine below .99. Flat changed 35 vs Graph. The numbers of active garments for Graph, Flat and Adaptive were 77, 101 and 90. These are training gradients only.

## Freeze before training

Follow [curve training](curve-assignment-training.md) with only the unrestricted assignment minimum changed as in the screen. Use the same Curve64 samples, unguarded centering, 1e-5 tie tolerance, base and diagonal loss, gradient clipping, initialization, AdamW, cosine decay, batches and order hashes. Cache all margins from training targets alone. Average both losses by total panels per batch. Train Flat and Adaptive from scratch. For the first 128 training rows and two epochs reproduce the original Graph head parameter for parameter with the generalized loss before expanding. For 10,000 rows and 18 epochs reuse the sealed Graph and Free controls. Do not choose checkpoints on development outcomes.

Evaluate on all 500 previously used development designs with the same Joint image plans, curves, predicted requests, closure and 10 mm projection budget. Reproduce the archived Graph drawings and verify paired input hashes. Keep failure, unmatched, cut, seam and fidelity metrics with the fixed independent checker. Report paired gains and losses by design and bootstrap uncertainty. Only advance Adaptive if independent verification exceeds **both** Graph and Flat, complete matches exceed Graph, joint successes do not fall below either, and mean panel IoU and seam F1 do not fall or cutting failures rise vs Free. This is a development screen. A pass does not establish generalization. A failure rules out promotion of this version. No use of held-out E1 or changes to the representation or claims.
