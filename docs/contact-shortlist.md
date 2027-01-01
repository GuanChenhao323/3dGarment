# S486. Can a matched panel contact narrow the numerical search?

[S485](incident-shortlist-results.md) retrieved observed vectors using only the ordered code and a global query. On a predicted panel pair, the same code may recur at unrelated locations. We test whether preferentially retrieving the same structural contact improves coverage at unchanged budget. This is a retrospective development test using fixed plans. Do not refit or inspect reserved records.

## Retrieval

Use both S481 Mix codes, fixed down to the gather subtype, and S485's image ranking, deduplication and budgets 1, 8, 32. For each code, keep all training occurrences at a matching contact ahead of all others. Inside each tier rank by image similarity, training index and physical vector. Backfill from the shared code inventory, omitting duplicate physical vectors across tiers. Use only observations. Check that every list has exactly the same length as its unrestricted counterpart up to 32. An entire observed vector is used together.

* Global repeats the S485 image list. Require its whole-design results to agree on each input.
* Contact uses the two panel masks around each stitch in execution order. Start each mask at that endpoint, retaining free and sewn positions around the entire cycle, the orientation flag, whether the two panels coincide and the positions occupied by this same panel pair. Do not use names, absolute edge indices, lengths, coordinates or placements in this match. The underlying planner and bundle order still depend on slots.
* Shift uses the same contact match but rotates the image query by 250 as before. It controls for the restriction alone.
* Address prioritizes the exact generated bundle address and structural option instead of the anonymous signature. This is a named diagnostic.

## Tests

Use the original signed sewn order and a single consistent correspondence. Keep 500, 111 and 42 denominators and report all 14 and 17 new directions. The first choice is a deterministic command per bundle. Larger lists give reference-assisted coverage. Compare all three alternatives with Global and Contact with Shift by paired differences and S461 contour intervals. Primary is Pair at eight, Contact against Global. Require at least five net gains with a positive lower endpoint and at least one new direction covered before pursuing a contact-conditioned selector. Also require at least five net gains over Shift to justify image-conditioned ranking within contacts. If only Address works, quantify dependence on named positions before any free-form transfer. If neither improves coverage, stop iterating on neighborhood retrieval and directly test how much numerical uncertainty remains within the observed structural conditions.

Keep all indexed results private and publish only checked counts. Run the first eight twice, then 500 and a full replay using a single CPU thread.
