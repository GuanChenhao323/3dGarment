# S239. Replace a connected panel group on a generated layout

[S236](joint-attrition-results.md) located 32 of 42 novel-graph failures at stitch count. The [degree intervention](profile-conditioning-results.md) shows that which panels carry the stitches also matters. [Earlier fragment retrieval](anonymous-fragments.md) joined a training prefix to a training suffix. Here we keep part of Joint's first generated structure and replace a connected set of panels using a training image's discrete layout. We study structural candidate availability before predicting any new coordinates or commands. [SewFusion](https://arxiv.org/abs/2609.23548) also distinguishes topology generation from panel geometry, and [seam correspondence reconstruction](https://arxiv.org/abs/2607.21213) studies connections between given panels. This test starts from the generated topology and can change the panel count.

## A cut with one or two retained panels on the interface

Form the undirected graph of distinct panels joined by at least one stitch, ignoring self stitches for connectivity. For each set of one or two anchors, remove them temporarily and take a connected component B of the rest. Require its neighbors outside B to be exactly the chosen anchors. Both B and its complement must have at least two panels. This enumerates every connected block of the specified sizes with one or two external neighbors. Unrelated disconnected panels can remain outside B.

Delete B from the generated host. For each anchor record the crossing edges in cyclic boundary order with their flip bits. Cut a training layout the same way and keep its B. Match the anchor lists by bijection. On each matched anchor permit every cyclic rotation preserving flip bits and cardinality. The donor anchor supplies only the order of attachment of the donor block. Redirect its connections to the corresponding host edges, preserving all other retained stitches, self stitches and free edges. Every exposed edge is consumed exactly once. This preserves local cyclic order on the interface, with no guarantee of a valid cut or drape. Concatenate retained host panels then donor panels in source order and round-trip the result through the anonymous stream. Keep no training coordinates, labels or identifiers in the generated actions.

## Matched blind proposals

Use the first 32 training neighbors by cosine similarity of the frozen Plain image embedding with stable training order for ties. The same 10,000 cached training layouts and 500 development images as S236 are used. As a negative control rotate the validation retrieval lists forward by one image, wrapping at 500. Keep the original host in every condition. Compare three replacements.

- Serial joins a host prefix to a donor suffix, or a donor prefix to a host suffix, at any panel boundary with the same live count. Require at least two panels in each part of each input. It may use a disconnected join with zero live count.
- One uses the connected replacement with exactly one anchor on both layouts.
- Two admits one or two anchors on both layouts. Each join still requires the same number of anchors on both sides.

Round-robin through donors by image rank. Visit legal edits per donor in deterministic cut order with one-anchor edits before two-anchor edits, and omit repeated training streams. Enforce 40 panels and 320 actions. Deduplicate proposals by the exact cyclic contour key (including all free edges and flips) against the host and previously accepted proposals. Keep up to 64 replacements per method, with at most 4096 raw trials each. A failed or exhausted search retains the original plan. Archive each candidate's edit and result. Check the first eight before extending to all 500, then seal predictions before scoring. Use the private server cache only.

## Decision

A reference may select any candidate, including the unmodified first plan, separately for each endpoint. Use the same graph, signed order and exact cyclic contour checks as S230. Report panel and stitch totals, proposal counts, limits, new hits over the original plan, and paired differences on 500 images, 111 unfamiliar contours and 42 new panel multigraphs. Compare 4 and 64 replacements. On new graphs also count signed hits outside the S174 Distinct four. This retrospective test cannot establish single-choice image accuracy, geometry quality, new styles outside the procedural corpus or T2.

Advance Two to autonomous ranking if, at 64, it supplies at least three more novel signed orders than both Serial and shifted Two, gives at least two such orders outside Distinct, and has at least as many exact unfamiliar contours as Serial. If it fails, check whether the unchanged part of the host already prevents the target, before changing features or increasing search. Do not tune the donor order on these outcomes.
