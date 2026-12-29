# S260. Supervise directed instructions on one image branch

[Branch replacement](branch-role-results.md) identified local sensitivity under supplied layouts. Test autonomous generation now. This is exploratory work on the same development set. It uses no new views and no anatomical class or sewing-call identifier at inference.

## Matched fits

Freeze Height, 10,000 front-view features, training-only bands, vocabulary, architecture, initial parameters, 18 epoch orders, AdamW, cosine schedule, clipping and final checkpoint. The Height objective is the summed negative log probability of the typed choice at each key, averaged over designs. Retain it with all true labels. Add a unit-weight conditional negative log probability for each selected structural option whose directed commands can vary. Use logits from one branch alone. Sum exponential scores over refinements with the correct vector of types and donor sides and divide by the sum over every refinement of that same structural option. Pool minimum and larger gathers on the same side. Do not add any parameters. This isolates training emphasis on the operation decision while leaving inference unchanged.

- Local uses the image window at the training height.
- Global uses the whole-image branch.
- Permuted uses Local with the extra labels permuted among training occurrences of the same structural option using the original shuffle. Main labels stay intact.
- Height retains its original joint objective and sealed outputs.

Verify the loss and gradient against enumeration, count genuinely ambiguous targets and verify the initial parameters and the main loss against Height. Pilot on 128 designs for two epochs before fitting all three arms. Report training diagnostics separately from accuracy.

## Generation and evaluation

Blindly decode each model's own complete layout and operations on all 500 original images with the Height exact-cover decoder, keeping invalid and missing predictions as failures. Also reattach each model's instructions to the same autonomous Height layout. Keep each producer's class medians, modal lookup and baseline choices for reproduction. No conditioning on reference masks, role availability, labels or source lists. Replay the first eight and seal before independent scoring.

Measure signed cyclic order, full type, full directed role and 3 mm program success. On named addresses also count matches, correct directions including equality, numerical hits and correct complete programs. Break out the 111 unseen contours and 42 unseen graphs. Compare Local with each control using paired changes and the earlier contour bootstrap. Keep the fixed-layout comparisons separate to identify whether improvements reflect different layouts.

Advance Local to drawing if on its own plans it gains at least five directed successes over Height, exceeds Global and Permuted on directed successes, loses at most five signed orders, two full signed programs and zero named directed hits relative to Height, and retains at least as many directed successes on the 111. Require a positive directed gain over Height on fixed layouts too. If only the fixed-layout gain reaches five and survives the global and shuffled controls, consider isolating the role gradient from the layout loss. Otherwise use the named transitions and amount errors to decide whether extra supervision helps at all. No change to the held-out protocol.
