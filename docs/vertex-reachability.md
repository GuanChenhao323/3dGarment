# Can a learned drawing leave the solver a feasible problem?

This is a development experiment using the [anonymous image model](anonymous-pattern-study.md). The strict test set stays closed. All four vertex heads share the frozen serial program backbone. This makes the measured arm a control for the **additional** loss only. It already has a program-supervised backbone. A separate plain serial generator omits all relation losses and never reads the training relation arrays.

## Drawing model and information access

The frozen model predicts an ordered list of edge actions, rule codes, curve types, relative controls, placement and local vertex coordinates. During training, feed it the training action streams. Cache the frozen 96-dimensional feature just before the last drawing layer in memory. Compress it to 32 channels per edge. At each vertex concatenate the current edge, preceding edge and their respective partners. A free edge points to itself. A small network adds a residual to the two normalized coordinates. Its last layer starts at zero. The additional 11,490 parameters use the first six epoch orders of the original model, or two for the 128-example pilot. AdamW starts at 0.003 with weight decay 0.01, cosine annealing to 0.0003 and gradient norm clipping at 1.0.

For validation, replay only image-generated actions. Require exact equality with the archived original geometry and both rule streams before changing the vertex outputs. Preserve all failures. The full generator produced [498 valid drawings on 500 images](../reports/vertex_generation_500.csv) in each arm. The two remaining inputs reached the action limit. The small pilot reached the limit for all 32 inputs. Its purpose is interface and accounting checks.

## Training losses

All arms fit the normalized vertices with smooth L1 at beta 0.1. The additional loss is the same smooth L1 on the positive part of the residual beyond 3 mm divided by 120 mm, multiplied by 0.1.

| Arm | Additional supervision | Per-vertex L1 radius used in loss |
|---|---|---:|
| fit | none | n/a |
| direct | declared relation | 0 mm |
| measured | inferred from training curve lengths | 10 mm |
| budget | declared relation | 10 mm |

For each edge, compute a relaxed interval of attainable lengths. Freeze vertices adjacent to arcs. The interval is exact for an isolated line under the endpoint budgets. For a Bézier curve with fixed controls in the solver, the integrated absolute derivative of each endpoint basis is one. The sum of the two radii therefore bounds length change. At generation, changing endpoints also moves the relative controls. The bound applies only to the subsequent solver step. Use the most favorable pair of lengths in the intervals, ignoring competition for shared vertices. For example, with long and short intervals [a,A] and [b,B] and gather ratio r, the residual floor is max(0, a/r − B, b − A/r). For ease with upper allowance e, use max(0, a/(1+e) − B, b − A). Zero lower bound gives no guarantee that a pattern is feasible.

## Diagnostics and comparisons

1. The fixed diagnostic keeps the original generated stitch addresses and their independent reference assignments. The evaluator uses the existing, tighter Bézier tangent and corner bounds in `seam_reach.py`. A ceiling counts complete designs that survive all necessary tests. A changed drawing may make the original correspondence implausible.
2. Recompute correspondences for each generated drawing, then freeze those for grading raw, equal, measured prediction, program prediction and matched reference projections. Recheck matches at the final coordinates. The reference arm is diagnostic. Its labels are unavailable to the other projections. Every projection has a 10 mm L1 endpoint budget. The raw drawing head has its own reported displacement from the frozen generator.
3. Report independent T2, complete correspondence, directed success at 3 mm, stability after rematching, T1 cutting issues, panel IoU, Chamfer distance and seam F1. Verified success requires both stable cutting and independent T2. The stricter unchanged result also requires success on the original addresses and preservation of their original reference mapping. IoU and F1 include zeros for invalid outcomes. Chamfer and per-design mean vertex movement are conditional on valid outputs. Maximum movement is the largest individual displacement. Contrasts resample paired designs 10,000 times.
4. Outlying vertex displacements motivated a second diagnostic after seeing the pilot. Project the offsets onto zero mean within each panel and a 10 mm L1 ball per vertex. In diagonal coordinates u = dx + dy and v = dx − dy the ball is a box. For each coordinate subtract the common shift that makes the clipped values sum to zero, using bisection. This minimizes squared distance to the proposed offsets. The separate 10 mm solver stage can bring cumulative movement to 20 mm. This control is exploratory.

## Reproduction

Use the environment and paths in the [anonymous runbook](anonymous-pattern-study.md). Keep all outputs in a fresh home directory. Run the 128-example and 10,000-example training stages sequentially. Reuse the archived serial predictions. The scoring scripts reuse the first eight per-case records in the full replay.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  python -B scripts/train_serial_plain.py "$FEATURES" "$d/data" "$d/fit" "$d/plain"
  python -B scripts/predict_serial_plain.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$d/plain_pred"
  python -B scripts/train_repair_head.py "$FEATURES" "$d/data" "$d/fit" "$d/vertex"
  python -B scripts/predict_repair_head.py "$FEATURES" "$d/data" "$d/fit" "$d/pred" "$d/vertex" "$d/vertex_pred"
done
d="$OUT/anonymous/full"
args=("$PAIR" "$REF" "$d/pred" "$d/score")
for flag in --first ""; do
  python -B scripts/score_serial_plain.py "${args[@]}" "$d/plain_pred" "$d/plain_score" $flag
done
args+=("$d/vertex_pred")
for mode in --anchor-only ""; do
  for flag in --first ""; do
    python -B scripts/score_repair_head.py "${args[@]}" "$d/vertex_score" $mode $flag
  done
done
python -B scripts/project_repair_head.py "${args[@]}" "$d/bounded" seal
for mode in anchor case; do
  for flag in --first ""; do
    python -B scripts/project_repair_head.py "${args[@]}" "$d/bounded" "$mode" $flag
  done
done
```

All per-case geometry, correspondence records, data identifiers and weights stay on the server. Each output protocol binds code and inputs. A new run with changed inputs needs a separate output directory.

## Fixed-map results and checks

The [unrestricted drawing heads](../reports/vertex_anchor_500.csv) and [bounded drawing heads](../reports/vertex_bounded_anchor_500.csv) use identical original correspondences. The denominators are 500 inputs, 498 valid outputs, 8,375 matched stitches and 147 designs with all stitches matched. The latter includes five designs among 111 training-unseen graphs. All five remain blocked for every arm. The counts below precede solving.

| Training condition | Blocked stitches | Surviving designs | Blocked with bounded generation | Surviving with bounded generation |
|---|---:|---:|---:|---:|
| Frozen original | 1,066 | 63 | 1,066 | 63 |
| Fit vertices | 1,039 | 62 | 1,037 | 63 |
| Direct declarations | 923 | 70 | 972 | 66 |
| Measured budget | 980 | 70 | 1,015 | 67 |
| Declared budget | 982 | 70 | 1,017 | 67 |

The two budget losses admit exactly the same designs within each movement condition. With unrestricted generation the declared budget loss admits three designs excluded by direct training and loses three others. With bounded generation it gains three and loses two. These inequalities can reject designs but cannot certify a simultaneous solution.

The [motion and barrier audit](../reports/vertex_barriers_500.csv) pools vertices over valid designs for movement quantiles. Its seam counts are restricted to the 147 complete original matches. The arc indicator counts a blocked stitch if either of its two edges is an arc. The type check ignores direction and amount. Exact ordered operation equality additionally requires identical order and numeric parameters, even for a symmetric equality.

```bash
for flag in --first ""; do
  python -B scripts/audit_vertex_barriers.py "$d/pred" "$d/score" "$d/vertex_pred" "$d/vertex_score" "$d/bounded" "$d/barriers" $flag
done
python -B - "$d/vertex_score" "$d/bounded" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
for folder in map(Path, sys.argv[1:]):
    rows = [json.loads((folder / f"anchor_{i:03d}.json").read_text()) for i in range(1, 501)]
    for name in ("original", "fit", "direct", "measured"):
        print(name, Counter(r["budget"]["ceiling"] - r[name]["ceiling"] for r in rows))
PY
```

## Independent rematching results on 500 images

All rows below use the visual program operations and count only original complete correspondences preserved through both the vertex and solver steps. Read the [unrestricted](../reports/vertex_unrestricted_summary_500.csv) and [bounded](../reports/vertex_bounded_summary_500.csv) tables separately. The extra 10 mm clipping in the second column applies before a separate solver budget.

| Vertex loss | Unrestricted | Clipped |
|---|---:|---:|
| Original generator | 24 | 24 |
| Coordinate fit | 27 | 25 |
| Direct residual | 28 | 27 |
| Measured budget | 23 | 20 |
| Program budget | 26 | 23 |

Against the direct loss the program budget objective gained five and lost seven designs [without clipping](../reports/vertex_unrestricted_contrasts_500.csv), and gained two and lost six [with clipping](../reports/vertex_bounded_contrasts_500.csv). All ten entries were zero on the 111 unseen structures. These results do not support switching to the budget objective.
