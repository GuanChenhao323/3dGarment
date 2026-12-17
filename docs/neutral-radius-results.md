# Why 10 mm cannot rescue most of the complete failing drafts

The [protocol](neutral-radius.md) examines the [neutral Free drawings](neutral-joint-results.md) using reference instructions at the original matches. Of 500 generated patterns, 319 lacked complete correspondence. Of 181 complete drawings, 100 verified, one missed cutting alone, and 80 had a residual above 3 mm after the privileged solve.

| First obstruction among the 80 | All | Unseen signed contours |
|---|---:|---:|
| At least one isolated seam fails the endpoint relaxation | 54 | 3 |
| Additionally blocked when edge direction and curve motion are fixed by the solver | 4 | 0 |
| Each isolated pair can pass but the full linear system needs more motion | 21 | 3 |
| Hard solver found a feasible 10 mm witness | 1 | 0 |

The first row allows the chord to rotate and bounds its length after moving each endpoint within its 10 mm L1 ball. It retains the predicted arc-to-chord ratio. The second test accounts for the fixed chord direction, curve support and scaling limits. The coupled test imposes shared vertices and loop closure and allows free straight edges to turn. These are restrictions of this decoder family. Redrawing a curve with different control parameters can change the answer.

There were 102 individually blocked seams in those 54 designs, including 70 gathers, 19 equalities and 13 ease intervals. We count seams here, not independent observations. Among the 80 cases, the minimum feasible radius was above 10 and at most 20 mm in 32 and above 20 mm in 47. The remaining case had a witness at 10 mm or less without a cut defect. We checked the reconstructed nonlinear residuals to 0.00001 mm numerical tolerance. The witness tests omit rematching and T2 and do not add a verified result.

**Decision.** Change the initial length allocation. A different objective within the same projection family could recover at most one of the 80 at 10 mm and the fixed addresses. [The next comparison](cone-allocation.md) moves predictions into the construction step. The 319 incomplete correspondences remain a separate limitation on generation.

[Diagnostic counts](../reports/neutral_radius.csv). After the neutral comparison, run the pilot, full audit and table check on the same private root.

```bash
check=(nice -n19 "$py" -B scripts/neutral_radius.py "$root")
"${check[@]}" --first
"${check[@]}"
"${check[@]}" --published
```
