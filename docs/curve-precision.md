# A numerical failure in the assignment loss

The first Graph run stopped before producing a final fit. Its assignment step used double precision and its gradient step computed the individual distances in single precision, then converted them to double before subtraction. This left the subtraction sensitive to rounding in both operands.

The [replay](../scripts/replay_curve_precision.py) uses the original 10,000 training inputs and the original 18-epoch schedule. It trains only the Graph head, which owns its optimizer and parameters. The first four epoch counts and both printed auxiliary losses matched the archived trace to the six recorded decimals. The original check then failed at batch 147 of epoch five.

| Calculation on the same selected assignments | Summed excess (mm) | Absolute difference from assignment (mm) |
|---|---:|---:|
| Linear assignment | 154.2852764792 | — |
| Original differentiable distance | 154.3109073639 | .025631 |
| Double precision differentiable distance | 154.2852764790 | 1.2 × 10⁻¹⁰ |

The allowed discrepancy for that batch was .0125 mm. One panel accounted for over 99% of the difference. Its signed triangle contributions nearly canceled in the area centroid. A coordinate relative to that centroid exceeded the largest boundary span by a factor of 600. A center outside the bounding box is inconsistent with a simple polygon of nonzero area. This is a conditioning problem even when the arithmetic passes the check.

In the [corrected implementation](../scripts/curve_assignment_loss.py) the selected nearest-point distances and their reductions are computed in double precision before returning the batch loss to model precision. Both comparison arms use the same precision and the same original tolerance. We restarted training from initialization and now save epoch states. The failed run is excluded from model selection. The [separate gradient probe](centroid-control.md) examines how often the center itself changes the update direction at frozen weights. The primary training comparison keeps its original centering rule.

The [reproduction notes](../paper/reproduction.md#incidence-compatible-curve-training) describe the training and replay commands. Only the server-side failure receipt includes the training rank and panel index.
