# The same-image draft improves local geometry on comparable panels

The [action audit](drawing-context-results.md) motivated using coordinates from the same 8B Program drawing that supplied the planner's votes. We held the guided plan and predicted instructions fixed. We moved each eligible centered panel one quarter of the way towards the draft, preserving its centroid. Scale-only interpolated only its RMS radius. Shift drew from the next design with the same predicted ring key, wrapping within each group. The [screen](panel-chord-transfer.md) was specified before scoring.

## Three distinct denominators

* On 500 development images, 468 source drafts parsed. The planner predicted 4,997 panels. On 1,711 panels the two predictions agreed on the name and every ordered free or sewn position, including partner address, orientation and operand.
* Restricting to repeated keys for Shift left 1,580 panels in 316 designs. This eligibility test depends on the development prediction pool. No reference was used to generate the coordinates.
* The independent named reference confirmed 1,036 of these panels in 226 designs. We measured local error only on these panels. The remaining 544 cannot be evaluated by direct vertex index under this test. This selection favors easier cases.

## Before closure and projection

We averaged errors over vertices or edges, then panels within a design, then designs. A chord is the straight segment between successive vertices. It differs from the length of a curved sewing edge. The last column compares centered shapes after each is divided by its own RMS radius.

| Start | Vertex distance (mm) | Absolute chord error (mm) | Absolute radius error (mm) | Unit shape error |
| --- | ---: | ---: | ---: | ---: |
| Original | 29.154 | 33.586 | 16.908 | .115762 |
| Aligned | 26.132 | 30.274 | 14.891 | .107408 |
| Shift | 30.958 | 35.125 | 18.888 | .121689 |
| Scale-only | 27.285 | 31.305 | 14.750 | .115762 |

Against Original, Aligned reduced vertex error on 170 designs and increased it on 56. The mean change was −3.021 mm (paired 95% interval −4.745 to −1.816). Chord error changed by −3.312 mm (−5.286 to −1.899). Compared with Scale-only, Aligned improved vertex error by 1.153 mm and normalized shape error by .008354, while radius error increased by .141 mm. The intervals resample supported designs, conditional on a fixed pool of proposals. They omit variation from source-pool construction, training and adaptive experimentation.

The local condition passed. The [whole-design protocol](panel-chord-execution.md) retains all 500 inputs and includes a fresh reference assignment for each changed drawing. This is where changes in neighboring panels, failed cuts and correspondence errors can offset a local gain.

[Candidates](../scripts/panel_chord_transfer.py) · [Independent measurements](../scripts/grade_panel_chord_transfer.py) · [Eligibility](../reports/panel_chord_coverage.csv) · [Errors](../reports/panel_chord_errors.csv) · [Paired differences](../reports/panel_chord_contrasts.csv) · [Decision](../reports/panel_chord_gate.csv)

The errors table reports lengths in micrometres. The contrasts table multiplies differences in millimetres or unit-free errors by one million before rounding.

## Source duplication and spillover

We [replayed](../scripts/audit_panel_sources.py) every mixture from two distinct design IDs and verified the same panel key. In 336 of 1,580 comparisons the raw source vertices were exactly equal across different designs. Centering with a tolerance of 1e−8 mm produced the same count. In 47 of the 316 designs, every mixed panel had this property and both arms shared the same solve. A different input image therefore provides a weaker control than a guaranteed change in predicted geometry. We keep these ties in the comparison.

Under Aligned, differential closure changed all 1,580 proposed panels and **748 other panels in 203 designs**. A panel counted as changed if any vertex moved by more than 1e−6 mm in L1. On 818 direct and 74 indirect panels a vertex moved by more than 10 mm before the final solver. Thus this experiment changes the drawing network's initial geometry, sometimes well beyond the radius allowed to the final projection. [Counts](../reports/panel_source_audit.csv) use the original pre-projection drawing as the common origin.

The full [execution results](panel-chord-execution-results.md) show why the screen alone was insufficient. Aligned increased mean IoU but verified 112 designs against 114 for Original.
