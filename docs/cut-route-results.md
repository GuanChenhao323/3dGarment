# A cut check before or after projection

In the [original comparison](blind-radius-results.md), Early introduced 18 cutting failures relative to Wide and removed two. [Choosing a drawing before solving](cut-route.md) reduced cutting failures from 80 to 71, while leaving signed verification unchanged. Choosing between two solved drawings removed all 18 by construction. The latter outcome requires access to a fallback, and cannot be attributed to learning.

## Where did the 18 come from?

The neutral draft failed T1 on 77 designs, the conditioned draft on 83. Each final check used the original geometry criteria. On ten of the 18 Early-only failures, at least one failure signature was absent from the neutral draft. The other eight retained only existing signatures. Nine of the 18 neutral drafts already failed and became clean under Wide. One of these nine also had a new signature in Early. Twelve Early-only failures involved self-intersections, ten involved spikes and one involved reversed orientation. Types overlap. Both Wide-only failures had new signatures relative to the conditioned draft.

The 18 Early-only failures occurred on 18 distinct target contour structures. None of the 16 Early verification gains had one of those structures. This small, selected comparison gives no basis for a rule keyed to garment identity. Structure keys were used only after the choices were sealed.

[Stage counts](../reports/cut_route_stages.csv) · [Signature overlap](../reports/cut_route_causes.csv) · [Types](../reports/cut_route_types.csv)

## Paired decisions on 500 image-generated designs

Both priorities in a pair take the only passing drawing when exactly one passes. Otherwise each keeps its preferred drawing. Pre checks the two drafts before a single local projection. Post checks the two final results with a common displacement envelope. Wide depends on the displacement reached by Early.

| Priority | Switches | Cut failures | Signed verified | Signed Joint | T2 | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PreEarly | 10 | 71 | 111 | 87 | 181 | .741197 | .769660 |
| PreLate | 4 | 70 | 85 | 72 | 124 | .742817 | .768805 |
| PostEarly | 18 | 62 | 112 | 88 | 181 | .740814 | .770212 |
| PostWide | 2 | 62 | 98 | 79 | 166 | .737613 | .764319 |

The primary PreEarly contrast gained 28 and lost two signed verifications, +5.2 points (3.2 to 7.4). Relative to Early, no design changed its signed verification or signed Joint result. Against PreLate there was one extra cutting failure on net and IoU fell by .001620. The primary rule failed.

The secondary PostEarly contrast gained 16 and lost two signed verifications, +2.8 points (1.2 to 4.6). Signed Joint gained 11 and lost two, +1.8 points (0.4 to 3.2). Both mean fidelity measures improved. The two priorities necessarily agree on all single-pass and double-failure cases for signed verification. Differences in signed verification therefore come from the 418 designs with two clean outputs. Against Early alone, PostEarly gained just one signed verification and one signed Joint pass. It still had 62 failures. This secondary result passes the [development rule](../reports/cut_route_gate.csv) and does not reverse either earlier negative decision.

[Scores, subgroup results and motion](../reports/cut_route_scores.csv) · [Paired comparisons](../reports/cut_route_pairs.csv). No priority achieved complete initial assignment on the 42 new multigraphs. These are repeated development comparisons. The 2,000-image primary test remains separate.

Reproduce from 1223a48c with the checkout and scripts on PYTHONPATH. Run `experiments/structure/cut_route.py ROOT`, then add `--full`, then run `experiments/structure/grade_cut_route.py ROOT PAIRED REFS`. Append `--published` to audit completed runs. Decision receipt `42f02956ca61ed4dca51006df74c27350f52e09fdc2ef999522cabbf6ff8ebd9`. Independent join receipt `c59637a51cb8b408c3fefc972060d5e79315f60bba8f6984555efd1be8fcab84`.
