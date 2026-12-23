# S106. Can initial placement distinguish panels with similar outlines?

[S102](free-competition-results.md) found 34 Geometry and 40 Program outputs where signed cyclic order exists but the chosen geometric panel map precludes it. They are a subset of the same 500 development inputs per generator. Some may share images. [SewFusion](https://arxiv.org/html/2609.23548v1) treats shape and rigid placement as separate continuous variables per panel. We ask a narrower question on our fixed 8B outputs. Is predicted placement informative about panel identity when centered curves alone give the wrong correspondence?

## Diagnostic only

Reuse the sealed S102 input records and the original raw drawings. Preserve the original matching, all denominators and failures. Check both generators on the first eight inputs and then 500. Require reproduction of the original signed matches on the order-compatible subset. Cases without an oriented sewing-order isomorphism have zero signed matches by definition. No E1 or physical evaluation. The reference geometry and placement are available only to this diagnostic. A positive result must lead to a separate reference-free generation intervention before claiming an improvement.

For each order-compatible drawing, minimize total panel cost by Hungarian assignment. Match edges on those panels by the original geometric rule including free edges. Record whether the proposed panel map admits any signed sewn-edge isomorphism, and whether the actual edge assignment preserves all stitch partners, cyclic order and flips. Keep all 500 designs, 111 unfamiliar contours, the initially blocked subset, and original complete matches. Report gains and losses relative to Shape. Do not optimize weights on this split.

- Shape uses symmetric centered outline Chamfer in mm.
- Center adds 0.10 times distance between polygon centroids placed in the initial 3D frame. Use the same Euler convention as the assembly code.
- Normal adds 10 mm times Euclidean distance between rotated positive unit z normals.
- Pose adds both terms to Shape. This is primary.
- Shift applies Pose after cyclically shifting the generated center and normal descriptors by one within drawing order. No shifts of geometry, placement in the original files or reference descriptors.
- Name assigns identical names first when available by using a penalty larger than any total shape cost for each mismatch. This is a separate diagnostic of named slots. It is not part of Pose.

## How costly is a correct map?

On each initially blocked drawing find the least total centered outline cost over all signed sewn-order maps by propagating a root edge through successor and partner links. Match disconnected components and isolated panels by minimum cost. Use every valid root, with deterministic ordering for ties. Check the resulting correspondence and its cost against the unrestricted optimum. Report the number tied within 1e−8 mm and within 2 mm total excess. Count outputs requiring a single transposition under this witness. For changed positions measure how often the two candidate target panels have identical centered outlines, or one matches the other more closely after reflecting its horizontal coordinate. Reflected shape alone does not prove semantic left-right identity. Also count same-name, 3D centroid and normal preferences between these competitors. These tests concern the selected witness and do not establish uniqueness.

If Pose restores signed matches on at least a quarter of the 74 blocked outputs, loses fewer than it gains overall, and beats Shift on both generators, test a drawing intervention using only generated poses and training geometry. Otherwise check whether the Name condition meets the same recovery and net-gain thresholds and consider a separate name-conditioned control. If at least half the blocked drawings admit a tied optimum, resolve identity ambiguity before moving vertices. Never move a panel to break a scoring tie.
