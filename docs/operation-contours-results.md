# Can a predicted operation help draw the panel before solving?

[Decision rule](operation-contours.md) · [Conditional coordinates](../experiments/structure/operation_contours.py) · [Generator](../experiments/structure/draw_operation_contours.py) · [Independent grades](../experiments/structure/grade_operation_contours.py)

## What information reaches the generator?

We use the [Joint planner and Free coordinate head](boundary-to-geometry-results.md) on 500 development images. Joint predicts which panels appear, their discrete boundaries and stitch partners. These labels and the [Aligned instructions](learn-command-totals.md) come from the planner, without reference geometry. All subsequent arms use the same topology, curve commands and placement. This is a slot-based comparison. The two independent 8B generators in the [width study](outline-width-results.md) are outside this experiment.

Training provides 109,440 panels from 10,000 designs. We group them into 866 combinations of panel name and ordered binary mask of sewn positions. For each predicted panel, rank the training designs in that group by image cosine similarity. Keep at most 16. Let $v$ denote the Free vertices, $z_j$ a candidate's vertices, and $C$ subtraction of the vertex centroid. Redraw the predicted panel in the same local frame using

$$v' = v + \tfrac12 \left(\frac{\sum_j w_j C(z_j)}{\sum_j w_j}-C(v)\right).$$

Image weights all candidates equally. Operation uses $w_j=4^{-d_j}$ where $d_j$ counts differences in local instruction labels between the predicted panel and the candidate. Each label specifies equality, ease or gather, and for a directed instruction whether this endpoint supplies the extra length. Count both ends of a self seam. Mode uses training lookup labels with the identical candidate list. Displaced uses the original predicted labels but draws candidates with an image 250 positions away. We do not use the amount in the weight. If no training panel has the predicted key, the proposal remains Free. We hold the Aligned instruction stream for subsequent execution fixed regardless of the information used to draw the panel.

These coordinates are proposals before any projection. The interpolation can move a vertex by more than 10 mm. It has no claim to respect the motion limit of the separate seam solver. We parse each drawing and recompute the independent panel and edge assignments. Clean requires complete correspondence, no cutting failures and no reference seam outside tolerance. A clean initial drawing is distinct from verification after execution.

## Implementation check

We discarded the first run. The serialized drawings use anonymous names such as `p000`, but the training bank uses role names. All 4,994 lookups missed and every arm silently retained Free. We preserved the original drawings and grade receipts (`c031e3b9` and `a6c11151`) on the server. They provide no evidence about the weighting rule.

Commit `f729a27e` restores each retrieval key from the planner's own ordered slots after checking edge counts, stitch addresses and orientations against the exported drawing. The geometry keeps its anonymous names. The fix uses no reference labels and preserves the registered formula, split and decision rule. A [regression test](../tests/test_operation_slots.py) requires retrieval on an anonymous loop and rejection of inconsistent stitch direction. In the corrected eight-image pilot all 86 panels had candidates and moved, and 71 had different coordinates under Operation and Image. The pilot reproduced exactly. The following tables use only the new archive.

## Results on all 500 inputs

[All groups](../reports/operation_contours.csv) · [Paired differences](../reports/operation_contour_pairs.csv) · [Decision](../reports/operation_contour_gate.csv)

Every arm returned 500 parseable proposals. Every one of the 4,994 predicted panels had candidates. Complete means that all proposed and all reference stitches participate in the independent transfer. A cutting pass concerns the geometric cutting checks alone. Matched and over count individual matched reference requests and violations on those matches. A change in contour can change the match, even though the stitch indices stay fixed.

| Drawing | Complete | Matched | Over | Cut pass | Clean | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 191 | 10,095 | 6,761 | 419 | 0 | .747301 | .766700 |
| Image | 199 | 10,045 | 5,683 | 436 | 2 | .732541 | .763774 |
| Operation | 199 | 10,044 | 5,704 | 463 | 3 | .736208 | .768981 |
| Mode | 197 | 10,073 | 5,763 | 463 | 3 | .732826 | .766046 |
| Displaced | 184 | 9,835 | 5,924 | 456 | 3 | .685312 | .745517 |

Operation gained 20 complete designs and lost 12 against Free. Against Image it gained nine and lost nine. Against Mode the counts were seven and five. Against Displaced they were 34 and 19. Operation also gained 48 cutting passes and lost four against Free. Against Mode two designs changed in each direction. Only three Operation proposals passed every initial check. Thus most of the 463 cutting passes still leave unresolved correspondence or seam violations.

The Image tie does not come from identical drawings. Operation changed 3,876 panels on 412 images relative to Image. Predicted and lookup labels differed on 1,682 panels, and 1,629 had different coordinates on 269 images. Operation shifted at least one coordinate on every drawing relative to Free. The median over designs of the largest vertex L1 displacement was 61.140 mm and the largest was 384.057 mm. IoU decreased on 291 designs and increased on 209 relative to Free.

## Coverage and decision

Under Operation the 111 unfamiliar contours yielded 11 complete designs, compared with ten under Free and twelve under Image. On the 42 unfamiliar graphs each method had one complete design. On the subset of 14 unfamiliar external graphs all had zero. None of the five arms produced any clean proposal among the 111. On every one of the 42 graphs, each arm lacked a candidate for at least one reference outline under the [rigid 10 mm width test](outline-width-results.md). The number of excluded target panels rose from 619 under Free to 670 under Operation. A complete stitch correspondence does not require a 10 mm outline match.

**Keep Free.** Operation missed two registered requirements. It tied Image on complete transfers, and its mean panel IoU was lower than Free by .011093. We did not run projection on the redraws. Any gain in cutting checks alone would overstate the result. The separate fixed-address analysis examines whether the same reference requests improved.

## Reproduction

Use the private [image input definitions](image-rival-margin-results.md#reproduction), with the archived Joint drawings, grades, connectivity labels and contact-voting receipt. No development reference path is required until grading. The first phase trains on 128 cases and verifies the same digest. Each full-bank invocation recomputes the 10,000-design grouping and checks the global nearest-image ranks. Use a single CPU thread.

```bash
set -e
draw=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS")
for phase in "--pilot" "--pilot --published" "" "--published" "--full"; do
  python -B -m experiments.structure.draw_operation_contours "${draw[@]}" $phase
done
sealed=$(sha256sum "$ROOT/slot_operation_contours/all/done.json" | cut -d" " -f1)
for phase in "" "--full"; do
  python -B -m experiments.structure.grade_operation_contours "$ROOT" "$PAIRED" "$REFS" "$sealed" $phase
done
```

For full replay of a sealed study pass `--full --published` to both modules instead of the loops.

| Stage | SHA-256 of done.json |
|---|---|
| 128-image bank | `685d2b40ffb29f8a7f8c5a248e5058d8011584a22b0bbcd87276cf031aec8abf` |
| Drawings | `4cf5692fd8d49aa06daab353248a6d06c36dd559f6de3546143663d9daa22818` |
| Grades | `af0efba4269c5adaf614c0b63fbbb1016a6425cd28637a50ddf240eb463ab1b5` |
