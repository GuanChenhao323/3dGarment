# Better local reach gave no additional complete programs

[Protocol](soft-veto.md) · [Removal counts](../reports/soft_veto_selection.csv) · [Scores](../reports/soft_veto_scores.csv) · [Paired transitions](../reports/soft_veto_pairs.csv) · [Decision](../reports/soft_veto_gate.csv)

**Retain Vector.** Soft took the 247 highest non-gather probabilities among 2,477 Separate gather requests. It used equality for these seams during closure and projection. We then reattached Interval to equality slots. The input image, generated plan, original edge vectors, retained amounts and 10 mm motion limit stayed fixed. All 500 images remain in each row. Projection completed on all 260 distinct changed outputs. Soft changed 126 images. Weak selected the globally weakest directed gather probabilities and changed 125. Within selected the weakest probabilities inside the same 126 images as Soft, removing the same number per image. The union covered 151 images.

| Policy | Complete | Cut failures | T2 | Signed verified | Signed Joint | Nonmodal hits | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keep | 184 | 80 | 181 | 111 | 87 | 155 | .740994 | .769419 |
| Soft | 185 | 81 | 185 | 114 | 87 | 152 | .740883 | .768408 |
| Weak | 186 | 79 | 185 | 114 | 87 | 149 | .740773 | .765042 |
| Within | 185 | 80 | 185 | 114 | 87 | 150 | .740484 | .766274 |

Nonmodal hits are correct directed requests within tolerance for reference gathers with a ratio different from 1.10. Soft chose 154 unmatched requests, 32 plain seams, 18 ease seams and 43 nonmodal gathers under the original geometric assignment. The last count includes incorrectly predicted amounts. After independent geometric rematching, total nonmodal hits fell by three. Soft gained two complete matches and lost one. Mean F1 fell by .00101088, just beyond the .001 margin. Signed Joint had no gains or losses for any arm. Without Interval attachment all four had 60 ordinary Joint passes.

## Why three verifications did not convert

The [post hoc check](../reports/soft_veto_gains.csv) shows that all three Soft gains already had complete geometric correspondence. All three executed their predicted instructions successfully, yet at least one declaration still disagreed with the target in each design. The same three designs passed signed verification under Within, and two also passed under Weak. No additional design passed signed verification in the 111 unfamiliar contours. The 42 new panel graphs remained at zero complete geometric matches. [Joint transitions](../reports/soft_veto_transitions.csv) show no change of membership.

For Soft against Keep, the gain of 0.60 percentage points in signed verification came from three of 325 exact contour groups. Those gains merged into one of 267 groups when consecutive free edges were collapsed. The [10,000-resample intervals](../reports/soft_veto_clusters.csv) were 0.00 to 1.28 and 0.00 to 1.70 percentage points, respectively. Both include zero. These [cluster checks](soft-veto-clusters.md) reuse the development split.

## From a risk score to a new drawing

The [location screen](gather-risk-ranking-results.md) examined errors on individual requested seams under two complete closures. The new comparison measures all seams after suppressing only the selected requests and reclosing the panels. For 301 compatible orders, Soft introduced 12–14 new exclusions and relieved 29–31. Its [conservative net reduction](../reports/soft_veto_bounds.csv) of 15–19 exceeds Weak's 2–14 but overlaps Within's 13–17. Each interval compares on a shared signed assignment. Separate extrema of newly excluded and rescued counts can be attained on different assignments. These ranges are geometric bounds, distinct from resampling intervals. The other 199 inputs have incompatible orders under every arm.

The local effect survives redrawing. The evidence does not establish improved execution of full reference programs or a design-level advantage over the within-image control. The screen and redraw use the same 500 development images. For the next method, distinguish a correct *interval of allowed lengths* from a correct *operation and amount*. Inspect which missing instruction would change an edit or a verified program on a held-fixed pair. Further tuning of the removal percentage on this cohort is low priority.

| Stage | Commit | Full receipt |
|---|---|---|
| S132 drawing | d169d505 | dce303c9e7068fa16c470edd60308e49336bb63a0e774088cfb0e5e4641063a1 |
| S133 grading | a8530d7a | 22b5521c688baea7ec0037eb983bd8228bf644e42f5241e5b814887c1ae3445e |
| S134 groups | 0510cdb4 | 3aad3b8f872d05d7828143a98ee13b5d47aff2587ad32b22462a0292bb324a1d |
