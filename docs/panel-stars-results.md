# Correct commands on individual generated panels

[Protocol](panel-stars.md) · [Audit](../scripts/audit_panel_stars.py) · [Independent count check](../scripts/check_panel_stars.py) · [Counts](../reports/panelstar_scores.csv) · [Paired intervals](../reports/panelstar_effects.csv)

**The original image reader did not beat a training lookup on unfamiliar contours.** Among 111 images, 104 contained at least one target panel with an ease or gather. The program had to recover every operation on such a panel, including ordinary joins to its other neighbors. The image prediction passed 17, 16 and 22 panels across the three fits. Mode passed 19, 21 and 23 on the same initial drawings. Two panels gained and ten lost across runs.

The primary contrast was −0.31 percentage points, with 95% paired intervals of [−1.36, +0.43] by image and [−1.37, +0.43] by structural group. We averaged panel fractions within each design and then over designs. The seven designs without eligible panels contributed zero in both arms. Reference lengths with stable matches and cutting, irrespective of the predicted instruction, passed on 70 versus 77 panels. Neither condition supports advancing this reader.

![Retention at successive checks and the paired comparison](../paper/panel_stars.svg)

## Where the losses occur

Counts below pool the three fits of Original. A panel must have at least one reference ease or gather. The three rows are nested. They are repeated measurements on the same development inputs.

| Designs | Target panels × fits | All joins initially | Same addresses after solve | All requests right | Both length tests | Also passes cutting |
|---|---:|---:|---:|---:|---:|---:|
| All 500 | 10,824 | 3,471 | 3,029 | 781 | 646 | 622 |
| Unseen contours, 111 | 3,852 | 663 | 521 | 89 | 62 | 55 |
| Novel panel graphs, 42 | 1,791 | 225 | 169 | 12 | 7 | 7 |

Of 3,852 panel evaluations on unfamiliar contours, 3,189 lacked the exact incident stitch set at the original geometric assignment. A further 142 lost at least one endpoint after projection and independent rematching. Among the 521 remaining, 432 had a wrong type, donor or parameter. Of 89 with correct requests, 27 failed the length checks, and seven more failed the garment-wide cut check. A passing panel says nothing about missing stitches elsewhere and does not check seam flips. Original yielded zero complete joint garments in the 111 across the three fits. The separately generated Marginal plans with Mode yielded one success across the three fits. For all drawings including plain-only panels, consult the panels rows in the table.

## Verification and replay

An initial implementation compared ordered pairs with canonical unordered keys. We discarded its output after it undercounted complete drawings. The corrected check canonicalizes set membership only, preserving order for the transfer and for donor judgments. A second implementation counts the matched ends of each panel, counting both ends of a self-join. It recovered the same initial sets on 1,227 distinct drafts within the 500 designs. Stable whole-garment joint successes had every stitched panel passing.

Use the [Typed variables](typed-links-results.md#replay) and [interval archives](interval-drawings-results.md#reproduction). Run `twice scripts/audit_panel_stars.py "$star" "$paired" "$refs"` for a new run. For an existing run use `--published` for full reconstruction. To check the sealed sets and regenerate the aggregate counts in memory, use `twice scripts/check_panel_stars.py "$star" "$paired" "$refs"`. The valid receipts in panel_stars_v2 begin 15cbeb7a and d2b6109a. Regenerate the figure from the public tables with `python -B scripts/plot_panel_stars.py`.
