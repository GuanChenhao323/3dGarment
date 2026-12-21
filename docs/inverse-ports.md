# S54. Can changing the stitches rescue a fixed generated drawing?

[Learning-based Seam Correspondence Reconstruction](https://arxiv.org/html/2607.21213v1) infers panel connectivity and detailed correspondences given flat pieces. Here those pieces are predicted. Before developing a second stitch predictor, measure how often the drawing even offers the required endpoints.

Use all 500 S29 Mode-selected raw drawings and their S44 independent geometric assignment. For each sewn target panel and target edge, ask for the inverse of the evaluation assignment. Preserve fixed raw vertices and edge definitions. Separate the existing complete assignments from the following disjoint cases, in order.

1. Some sewn target panel has no assigned predicted panel.
2. A sewn target panel has a match, but it has fewer candidate edges than required sewn endpoints on that panel.
3. An assigned panel has sufficient edges, yet an endpoint is missing under the actual assignment.
4. All target endpoints exist but the set of sewn edges must change, including stitch count errors.
5. All target endpoints exist and the generated sewn edges are exactly those endpoints. Only their partners need to change.

On groups 4 and 5 substitute the exact reference wiring by inverse assignment. Keep reference flags in this diagnostic. Recheck correspondence from scratch and verify that the sets of endpoints and unordered stitches match the reference. Reuse S44 for the original complete cases. Compare projecting the rewired geometry with equality against projecting the same geometry with exact declarations. Apply the usual 10 mm solver and independent T2, cut, directed residual and stable rematching checks. Neither wiring nor declarations can be accessed at inference. Stitch F1 and transfer ignore flips, so this is not an orientation or physical assembly test.

If rewiring with declarations produces at least five additional verified drawings, prioritize learning the changed pairing if group 5 alone clears five, or jointly predicting endpoint membership and pairing otherwise. Below five, prioritize the panel inventory or geometry. The observed gain is specific to this assignment and solver. No impossibility claim about all generators. Pilot 16 before the full replay. Report unfamiliar contours and graphs separately. No held-out inputs.
