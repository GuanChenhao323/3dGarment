# Fewer seams outside the repair budget, more initial violations

[Protocol](novel-closure.md) · [Outcomes](../reports/novel_closure.csv) · [Same-map contrasts](../reports/novel_closure_pairs.csv)

Among the 42 supplied-histogram designs, 20 lack any matching signed sewing order. The remaining 22 have 1,230 joins. Preserve the three decisions that can confound a closure comparison, namely the generated stream, unconstrained geometric estimates and cross-design correspondence. Change only the relation used when closing the contours. Measure before the final solver.

| Closure | Excluded seams | Seams over 3 mm | Designs with no exclusion | Initial cutting failures |
|---|---:|---:|---:|---:|
| Independent lengths | 172 | 956 | 0 | 11 |
| All equal | 162 | 279 | 2 | 14 |
| Predicted | 121 | 310 | 1 | 13 |
| Shift the requests | 259 | 481 | 1 | 13 |

Exclusion means even the relaxed individual endpoint intervals cannot meet the reference requirement within 3 mm at a 10 mm budget. Each column of seam totals permits its own best legal map. To compare interventions, minimize and maximize their **difference on one common map**. For a connected component with n seams and error counts X and Y, accumulate nonnegative costs n + X − Y and n + Y − X. Minimize each across local maps, then solve the assignment of interchangeable components. Subtracting the total seam count gives the lower bound for each signed difference.

Every aggregate interval collapsed to a point. Against equality, Predicted avoided 41 exclusions, improving 12 designs and hurting six. It had 31 more initial violations, improving eight designs and hurting 14. On the nine exact contours its net savings were 17 exclusions and its extra violations were four. On the other 13 those numbers were 24 and 27. Shifting declarations one seam cost 138 exclusions and 171 violations versus Predicted.

One design escaped all exclusions under Predicted, compared with two under equality. A smaller sum of severe errors did not translate to a higher count of unblocked garments. This is a restricted mechanism check. [Transfer to image-only plans](image-closure.md) and split the change by reference relation before deciding what to train.

Code 0a66a5cf. First ab441798556e4df912630da09acbf4eb08a0c613d0b3f53f4cdac28f4bfa6fca. Full 5988b00ef954dac71b43590d69b1dc76d5ce169c831a954a594b57a3492108ab.
