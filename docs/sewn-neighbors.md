# Can adjacent partners disambiguate the next stitch?

The [count experiment](join-counts-results.md) often recovered the right panel graph with an incorrect signed order. An exploratory check of the sealed assisted records found a partner panel error on 33 of the 42 unfamiliar graphs with correct sewn positions. The [earlier transition model](boundary-transitions.md) changed operation vectors after choosing the stitching. Here neighbors can change the pairing itself.

## Intervention

Start with the archived Predicted image-only plan. Fix only the list of panels and the number of stitches for every unordered panel pair, including self joins. Keep the image logits for prefix, sewn status, individual stitches and operation choice. Reoptimize boundary sizes, positions, partners and flips under the original constraints. The count model terms are constant within this domain. No geometry, pairing or declaration from the evaluation reference enters this test. Include the original Predicted, Bundles and Coupled as comparisons. Replay the zero-bonus optimum against Predicted's score. The two additional comparison models may choose different graphs.

For each training design sort the sewn positions on each panel by boundary index, close the cycle, and include the self transition for a single sewn position. A state is one end of an individual stitch with its own index, partner panel and index, flip and serialization. Learn empirical frequencies on 10,000 designs. Let p(v) be the marginal frequency of state v among sewn positions on this panel and q(v|u) its empirical probability after u. Add half the following score for each transition u to v, averaging the two endpoint contributions to each stitch.

- Marginal uses log p(v).
- Neighbor uses log [0.1 p(v) + 0.9 q(v|u)].
- Permuted uses the same formula after shuffling successors across occurrences on the same named panel with seed 1212. Both endpoint histograms are unchanged.

Each cycle counts every selected endpoint once. The joint score is a potential, with no claim of a normalized distribution over cycles. Unseen transitions remain feasible. A sparse solver can add positive bonuses only for observed transitions. A bonus needs its two selected endpoints and no other selected endpoint on the open interval in between, including across index zero. Enforce at most one predecessor and successor per selected endpoint. Verify the recomputed score and compare against enumeration for tiny problems. Keep the 2,000-node limit and charge every failure.

## Decision

Fit on the first 128 training rows before the full fit. Decode 16 images then 500. Seal before grading. Use the original 500, 111 unfamiliar contours and 42 unfamiliar graphs with contour-cluster paired intervals. Primary outcome is signed cyclic order. Secondary outcomes are discrete contour, directed operations and complete instructions at 3 mm. Test whether Neighbor recovers at least ten additional orders overall relative to each of Predicted, Marginal and Permuted, with no decrease in complete instructions versus Predicted and at least one more order on unfamiliar graphs than each of the three. Do not promote to a new drawing run unless it also matches or beats Bundles on overall order and full programs. The frozen generated graphs cap success at 297 and six on all and unfamiliar graphs respectively.

Only after sealing the image results, run a separate diagnostic on the 500 reference graphs with correct sewn positions, using the same scoring rules. Compare to the archived Mask arm. If at least five additional unfamiliar orders appear versus every control there but the image effect fails, separate the limits imposed by the generated graph from those due to uncertain positions. If Marginal explains the gain, keep the simpler model. Leave E1, simulation and drawing unchanged.
