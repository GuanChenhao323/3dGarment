# When does a generated outline imply the wrong sewing partner?

An image decoder may recover which panels connect and still draw a sleeve that looks more like a bodice than its intended counterpart. A matcher that sees outlines alone can then prefer a pairing that breaks the recovered sewing graph. We use this discrepancy as a training signal. Two ingredients make the test meaningful. Geometry must retain concavities along the boundary, and the loss must allow interchangeable panel roles.

## A three-panel example

Consider three panels joined along a path, $A$ to $B$ to $C$. Suppose the following illustrative distances in millimetres compare predictions (rows) with reference panels (columns).

| | A | B | C |
|---|---:|---:|---:|
| Predicted A | 4 | 0 | 6 |
| Predicted B | 0 | 4 | 10 |
| Predicted C | 10 | 6 | 0 |

The minimum-cost assignment has cost zero. It sends the middle panel to one end of the path. Keeping the middle panel in place and allowing either order of the ends gives costs eight and twenty. We charge the excess of eight, normalized by panel count. Conversely, interchanging two endpoints can yield an excess of zero even if their recorded identities differ. The separate coordinate and contour terms still supervise individual panel geometry.

## Loss and computation

During training the model sees the recorded action sequence. The predicted and target shapes therefore share the same undirected panel multigraph $H$. Each stitch contributes one edge, including loops and repeated connections. Let $C_{ij}$ be the symmetric mean closest-point distance between predicted contour $i$ and target contour $j$. We sample 64 points at equal arclength after subdividing each edge and subtract the area centroid. Distances are in millimetres. Define $c(\pi)=\sum_i C_{i,\pi(i)}$. For a design with $n$ panels put

$$
G = \frac{\min_{\pi \in \operatorname{Aut}(H)} c(\pi) - \min_{\pi \in S_n} c(\pi)}{n},
\qquad
D=\frac{\sum_i C_{ii}}{n}.
$$

The identity preserves the graph. Since the unrestricted assignment also has nonnegative cost, $0\le G\le D$. The gap is zero exactly when at least one unconstrained optimum preserves incidence. This does not guarantee that a specific implementation chooses such an optimum in a tie. Incidence alone leaves open the cyclic order of stitches, endpoint orientation, directed gather ratios and ease allowances.

We compute the unrestricted optimum by linear assignment. For the constrained optimum we [group interchangeable panels](../docs/contour-proxy-results.md#avoiding-factorial-enumeration) and solve the assignment inside each pair of corresponding groups. We sum the selected differences across a batch and divide by the total number of panels. Away from changes in the active assignments, the derivative of the gap with respect to $C$ is the difference of the two permutation matrices divided by $n$. This limits the additional gradient to rows on which the two solutions disagree. In the implementation we omit the term for excesses within $10^{-5}$ mm in total. We also take the active nearest points as fixed when differentiating each selected distance.

Both trained heads add $0.25D/120$ to the original geometric objective. Graph further adds $G/120$. The gap can decrease either by improving a valid assignment or by making an incompatible one more expensive. This is why a reduction in training loss alone is insufficient. The [development test](../docs/curve-assignment-training.md) checks panel IoU, pairing F1, cutting and independent verification on each generated pattern.

## What the loss cannot fix

At inference both heads use the same predicted graph and seam instructions. Neither sees target geometry, target incidence or a target correspondence. The constraint solver continues to act on the generated addresses. If the planner misses a connection, both heads inherit that mistake. If a gather is assigned to the wrong side, better panel matching alone may expose the error without correcting it. Only the full independent check can establish whether the result both matches and implements the requested construction.
