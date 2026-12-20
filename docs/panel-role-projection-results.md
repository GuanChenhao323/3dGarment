# How much does a consistent panel contribute?

[Role protocol](panel-role-projection.md) · [Execution protocol](free-panel-execution.md) · [Amount screen](anonymous-role-amounts.md) · [Amount execution protocol](anonymous-execution.md)

## What can be changed on the same drawing?

Each image supplies a generated drawing from each of three Typed Sum fits (1212, 1214, 1215). All readers for that image and fit see the same Free coordinates and candidate stitches. The generator chooses panels and partners from named slots. Only the new readers dispense with names. The three fits share a Shape reader and the same 10,000 training programs. All 500 development images remain in each denominator. We reused 875 distinct within-image drafts. The 111 previously unseen oriented contours include 42 new unsigned panel multigraphs. Both are within the source collection.

We record an event for each image and fit, hence 1,500 events on 500 images. The paired differences give equal weight to each image after averaging over the three fits. Intervals use the 2.5th and 97.5th percentiles from 10,000 resamples of the 325 reference contour groups. They describe this development sample conditional on the fits. We used the same images for successive design decisions.

## What does the panel constraint change?

For each candidate stitch, Shape scores equality and both directions of easing and gathering. Edge subtracts log(2) for each endpoint whose role is unavailable on a compatible training boundary. Panel charges the same penalty but must choose one compatible profile to explain all endpoints of a given panel. An unsupported panel incurs no penalty. We maximize the sum of local scores less the penalties by eliminating discrete profile variables. All programs remain admissible. The [exact implementation](../scripts/panel_role_projection.py) handles self joins and parallel stitches. The [tests](../tests/test_panel_role_projection.py) compare it with enumeration.

The first comparison allows cyclic alignment of sewn edges preserving order and flip. The second uses the initial geometric assignment. A correct role includes the operation and directed side. A complete program also requires all numerical predictions within the 3 mm reference tolerance. Neither test uses the projected answer.

| Reader | Cyclic roles | Cyclic programs | Mapped roles | Mapped programs |
|---|---:|---:|---:|---:|
| Typed | 604 | 337 | 427 | 283 |
| Mode | 455 | 314 | 338 | 271 |
| Shape | 546 | 279 | 398 | 235 |
| Edge | 546 | 279 | 398 | 235 |
| Panel | 558 | 283 | 402 | 239 |
| Panel on 64 neighbours | 563 | 283 | 408 | 239 |
| Panel with shifted image | 262 | 191 | 197 | 158 |

Of 1,500 events, 904 admitted a cyclic alignment and 549 had a complete initial geometric match. Panel changed 468 stitches on 282 events, reducing endpoint disagreements with the best whole training profile from 1,091 to 366. Edge left 1,007. There were 29 unsupported panels. The additional mapped programs over Shape and Edge came from just **two images**, four gains and no losses, +0.27 percentage points [0.00, 0.75]. Against Typed, Panel gained two events and lost 46. Consistency with a training profile alone provides weak evidence for correctness on the current image.

[All readers and strata](../reports/freerole_counts.csv) · [Changes against Panel](../reports/freerole_effects.csv) · [Profile disagreements](../reports/freerole_choices.csv)

## Separating the numerical parameter from the operation

We exchanged numbers only where Typed and Panel agreed on the operation and donor. This changed 8,349 values. Panel rose from 239 to 270 mapped programs, with no losses. Typed fell from 283 to 253. The exchange left both counts unchanged on the 111 unseen contours. See [exchange totals](../reports/roleswap_totals.csv) and [paired transitions](../reports/roleswap_effects.csv).

We then kept Panel roles fixed and indexed 77,669 directed training observations. Starting from the donor and receiver, Structure reads each boundary once. It records free slots, flips, relative offsets on the two incident panels, and contacts with third panels. Context adds the predicted roles along these cycles. It backs off to Structure, then to the operation alone. On the 10,335 directed proposals, Context used 9,311 full keys, 695 structural keys and 329 operation-only keys. At each level we choose the observed value covering the most training acceptance intervals. Median uses the median of the same pool.

| Numerical estimate | Mapped programs | Correct directed seams | Correct directed seams on the 111 |
|---|---:|---:|---:|
| Shape | 239 | 1,927 | 411 |
| Operation only | 248 | 1,665 | 366 |
| Structure | 270 | 2,022 | 437 |
| Context | 273 | 2,013 | 449 |
| Median | 269 | 1,924 | 403 |

Context gained 34 mapped programs and lost none against Shape, +2.27 points [0.70, 4.06]. Compared with Structure, it gained three and lost none, +0.20 [0.00, 0.66]. It recovered nine fewer directed seams overall. The extra 12 correct directed seams on the 111 left the number of complete mapped programs unchanged at seven. Only 14 of 333 events on this subset had a complete initial geometric match, including zero of 126 on the nested 42. No estimate on these fixed addresses can supply a missing correspondence.

[Counts and backoff levels](../reports/portamount_counts.csv) · [Amount contrasts](../reports/portamount_effects.csv)
