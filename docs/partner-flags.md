# Can image evidence about sewing operations resolve partner choices?

The [training inventory](partner-inventory-results.md) found both named adjacency choices for 47 of 59 errors. A local classifier conditioned on a known pair would already have been given part of the answer. Instead, test a small, address-free description of a whole garment. Use three binary flags for the presence of ease, gather at 1.1 and gather above 1.1 following the training operation bins. Discard orientation, names of operands and counts from the flags. Inference receives no target operations, slots, reference edges or matches. Keep the reserved experiment closed.

## Blind screen

Use the same 10,000 training rows and standardized, clipped image features as the Joint planner. Extract training flags at opening actions only. For each development image predict the three probabilities by the mean flags of its 25 nearest training images by cosine similarity, breaking ties by training order. Use all training images regardless of panel set. Score each training adjacency for the predicted panel set by the mean expected agreement of the three flags with its training occurrences, weighting each flag equally. Also run each flag alone. Break ties by training frequency then lexical order. Use the original Joint prediction if its names are missing from training or its adjacency is absent from that list.

Compare against the same restricted frequency choice, the next development image's predicted flags in cyclic order, and the modal adjacency among up to 25 nearest training images with those names. Also keep the original Joint adjacency. All rules only propose panel neighbors. These proposals do not specify full patterns. Seal blind outputs before evaluating on the reference. Run the same 16 pilot ranks before the 500 cases, single CPU thread.

## Assessment and decision

Check anonymous simple adjacency on all images, on the 47 errors having both named choices, and on 111 unseen contours and 42 novel graphs. Count gains and losses against Joint. In the 47, separately test whether the training fractions of each flag differ by at least 0.5 between the two named candidates and whether the predicted flag favors the target, prediction or ties. These diagnostics depend on knowing the reference. A ranking advantage over the original choice can still lose to a third candidate.

Proceed to full structural decoding using this summary only if the three flags recover at least ten of 47, improve the 500-image count over Joint, restricted frequency and shifted flags, and do not reduce adjacency accuracy on the 42 novel graphs relative to Joint. Include the direct image comparison to judge whether any advantage is specific to instructions. A failure limits this three-flag readout. It leaves open whether panel-localized quantities can help.
