# Pooling local support left almost every graph unchanged

We [pooled active-state scores](presence-mass.md) on 500 development images without changing the Joint model or the constraints. All plans decoded. Each raw slot chooses its highest score independently. The constrained decoder must also select stitch partners covering each occupied position exactly once. The slot set uses the training names. Graph and contour comparisons allow renaming.

| Bonus | Changed plans | Correct local panel sets | Correct constrained panel sets | Correct panel count | Panel graph | Oriented order | Exact contour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint, none | 0 | 367 | 387 | 409 | 316 | 301 | 177 |
| Panels and links | 9 | 370 | 387 | 410 | 317 | 302 | 177 |
| Panels | 3 | 370 | 387 | 410 | 317 | 302 | 177 |
| Links | 6 | 367 | 387 | 410 | 317 | 302 | 177 |
| Shifted bonuses | 7 | 365 | 387 | 410 | 317 | 302 | 177 |

Pooling both added 17 local panel predictions, reducing missing names from 297 to 282 and increasing extras from 167 to 169. In the constrained solution it added 11 panels, reducing missing names from 276 to 269 and increasing extras from 164 to 168. Neither the set of designs with correct constrained names nor the set with exact anonymous contours changed. Graph accuracy improved by one design with no loss (+0.2 percentage points, 95% paired interval 0 to +0.6 by design, 0 to +0.65 by signed contour group). All four interventions achieved the same total, including the wrong-image bonus. Each still recovered six of 42 novel graphs. The [adoption test](../reports/presence_decision.csv) failed. Do not draw these variants.

[Original failure strata](../reports/presence_scores.csv) help identify why. The single gain came from the 91 designs with the wrong panel count. In a second set of 69, even unweighted adjacency between distinct panels was incorrect despite the right panel count. The constrained decoder already chose the correct named panel set in 59 of those 69. None of the four variants recovered any of these 69 graphs. Better presence prediction alone cannot specify which of the selected panels meet. This separation suggests examining how many distinct partner configurations coexist for a fixed panel set and whether differences in predicted instructions distinguish them.

[Paired changes](../reports/presence_pairs.csv) · [Reproduction](redraw-replay.md)
