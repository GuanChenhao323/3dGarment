# How much of the gather failure can a geometric solver remove?

The new construction found more solutions when supplied with reference instructions. With generated instructions it improved self-checks but left independent verification unchanged on the Program arm.

![Geometric reach and instruction recovery](../paper/chord_reach.svg)

## Reference intervention

The [two-proposal comparison](redraft-results.md) found that the strongest gain from procedural supervision was confined to designs with no gathers or with only the common 1.1 ratio. We studied all 303 development designs with at least one other gather ratio. We joined the archived image generations to the original assignment, independent declarations and [old fixed-control exclusions](free-seam-bounds.md). This [first study](gather-chord-reach.md) uses references to diagnose geometry. The two drawings come from different adapters and neither has access to the other's shapes.

| Generated output | Rejected | Parsed, incomplete | Complete | Excluded by old bound | Verified with declared rules |
|---|---:|---:|---:|---:|---:|
| Geometry | 18 | 238 | 47 | 32 | 15 |
| Program | 19 | 247 | 37 | 24 | 11 |

The incomplete counts include six and seven outputs without any matched stitch respectively. Of 303 images, 32 had two complete proposals and 20 had one. **251 had no complete proposal.** Retaining the initial match makes verification impossible on these 251, regardless of movement. This is a limitation of the generated proposals under the fixed matching convention. Sampling of similar panels can itself [affect correspondence](paired-contour-results.md).

With the original endpoint solver and reference requests, seven of the successes were shared, so the exact union was 19. Both arms had one verification under their respective predicted rules (Geometry with Procedure, Program with Emitted). These two successes occurred on distinct images. We report union counts as a diagnostic. No deployed method sees the reference that would choose between outcomes.

## Length bounds under endpoint similarity

Move each vertex by at most D in L1 distance. Carry the internal controls of each curved edge through the similarity of its endpoints, including the radius of an arc. This changes the [original model of movement](handle-reach-results.md), which froze circular arcs and separately limited controls. The cap in the new model only applies to vertices.

Let the original chord be v, with absolute coordinate values a ≥ b. Its length ratio k is the original curve length divided by the original chord length. Every new chord is in the L1 ball of radius R = 2D around v. The maximum Euclidean norm is √((a+R)²+b²), attained by extending the larger coordinate. For R ≤ a−b the nearest point shortens just the larger coordinate, so the minimum is √((a−R)²+b²). For R > a−b the remaining coordinates balance and the minimum is max(0,a+b−R)/√2. Multiply these limits by k. A zero chord lacks a similarity frame and is unsupported.

Each length pair must satisfy two inequalities. For gathering, the absolute difference between the donor length divided by the multiplier and the receiver length must be at most 3 mm. For ease, divide the donor length by 1 plus the allowed ease in the upper inequality, leaving the opposite inequality unscaled. We [test disjoint intervals](../scripts/solve_chord_cones.py) independently, allowing different positions for shared vertices. An exclusion has a directed lower residual above 3.00001 mm. Relaxing vertex sharing makes this a necessary test. It cannot certify that all constraints can hold simultaneously.

## Constructing a common drawing

For each inequality write the left and right lengths as weighted chord norms, with tolerance 2.99 mm. Replace the norm on the right by its projection on the original unit direction, a lower bound. This conservative step is related to [Lipp and Boyd's convex-concave procedure](https://stanford.edu/~boyd/papers/cvx_ccv.html). Keep the same right-hand plane. Begin with one supporting plane for the left norm. When a solution violates a norm inequality, insert a plane in its current left chord direction. All seams sharing a vertex use the same two displacement variables.

The objective minimizes peak L1 travel plus .01 times the mean L1 travel. Each chord retains a positive projection on its original direction. We stop after 32 linear programs or a verified norm solution, then rebuild the actual curves and check the directed residuals. The construction is conservative. Solver failure cannot certify that the interval test is tight. The final independent check additionally requires T2, cutting validity and the same complete correspondence after rematching.

| Vertex cap | Excluded on every complete proposal | Images with a common seam solution | Images with a verified solution | Newly verified / lost vs original |
|---|---:|---:|---:|---:|
| 10 mm | 28 | 24 | 23 | 4 / 0 |
| 20 mm | 11 | 41 | 38 | 19 / 0 |
| 40 mm | 6 | 46 | 42 | 23 / 0 |
| 80 mm | 2 | 50 | 44 | 25 / 0 |

The first two counts partition the 52 images at each tested cap. Per drawing, one Program case at 10 mm and one Geometry case at 20 mm remained unresolved. For each candidate we constructed one solution with an 80 mm limit and recorded which smaller caps it met. The last column compares the union after retaining the archived solution whenever the construction was unavailable at that cap. At each cap this union equaled the union of new verified solutions. All four 10 mm gains remain gains under this fallback. The [full tables](../reports/gather_chord_scores.csv) include displacement eligibility, geometry metrics, solver failures, cutting and rematching by adapter. The [union table](../reports/gather_chord_union.csv) counts images.

At 10 mm, gathers account for 97 of 108 [excluded seam pairs](../reports/gather_chord_edges.csv), including repeated images across adapters. For 64 of those 97 the donor remained too short even after maximizing its length and minimizing the receiver. For the other 33 the receiver remained too short. The old movement model excluded all complete proposals on 31 images, compared with 28 under endpoint similarity.

Only 152 of the 303 source patterns satisfied every directed reference request within 3 mm. Restricting to these sources left 45 images with at least one complete proposal. Verified unions were 18 under the old intervention and 21, 33, 37 and 39 under the four budgets. This check limits attribution to generator error where even the reference geometry is inconsistent.

The [decision rule](../reports/gather_chord_gate.csv) advanced 10 and 20 mm. At 40 mm mean stitch F1 on the 37 complete Program drawings fell by .006475, above the allowed .005 loss. The 80 mm setting was diagnostic only.

## Transferring the construction to predicted instructions

The [predicted-rule experiment](predicted-chord-reach.md) used all 500 images, including rejections. The Geometry generator uses Procedure (G). The Program generator uses its emitted operations (E) or the identical address lookup on its own drawing (P). Procedure is trained on drafting declarations. Neither decision nor construction has access to the test garment's declarations, input group or reference assignment.

At 10 mm we retained the previous endpoint output if all predicted requests were satisfied on a structurally valid cut. Otherwise we tried the new solution from the original drawing, accepting it only if it passed those same checks within the cap. At 20 mm both arms also had the option of a second 10 mm endpoint step on the old solution. The new construction was a fallback after this local control. It had extra computation. We computed one 20 mm candidate from the original drawing to test against both budgets. Declared and predicted interventions therefore have different search limits and fallback policies.

| Program with emitted instructions | Own requests met | Self-check | T2 | Complete | Strict | Verified | Joint | Cut failures | Repairs / harms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local 10 | 156 | 155 | 108 | 126 | 78 | 76 | 64 | 38 | 332 / 140 |
| Chord fallback 10 | 184 | 184 | 111 | 126 | 78 | 76 | 64 | 35 | 355 / 143 |
| Local 20 | 194 | 193 | 115 | 126 | 78 | 76 | 64 | 38 | 352 / 140 |
| Chord fallback 20 | 237 | 237 | 120 | 126 | 78 | 76 | 64 | 34 | 380 / 149 |

At 20 mm the five T2 gains were on incomplete drawings. All Strict, Verified and Joint decisions on E were unchanged under both comparisons. Mean IoU fell by .000277 relative to Local 20 and stitch F1 increased by .000043. The [paired intervals](../reports/predicted_chord_pairs.csv) resample 500 designs or 325 reference contour groups 10,000 times with seed 1212. The new solver became available on 44 E drawings at 20 mm. Of these, 38 had incomplete correspondence. Among the six complete drawings, four programs contained type errors, one had a numerical error and one recovered the entire program within tolerance. None verified. One of the six lost correspondence after projection and four still had an excessive reference residual. These failure labels can overlap.

On the 303 nonmodal images the E self-check rose from 40 to 61 at 10 mm and from 67 to 102 at 20 mm. Only one image verified in each condition. This is why the paper reports independently verified results alongside the model's own checks.

G gained two verified designs at 10 mm and none over two local steps at 20 mm. P gained none at 10 mm and one at 20 mm. The [two-drawing selector](redraft-results.md) using G and E verified 87 designs with each solver at each cap. Using G and P instead lost one verification under each fallback. No comparison passed the [adoption criteria](../reports/predicted_chord_gate.csv). Neither solver verified a novel graph. We retain the original solver as the primary comparison. See [all strata](../reports/predicted_chord_scores.csv), [accepted updates](../reports/predicted_chord_use.csv) and [solver status](../reports/predicted_chord_status.csv). The zero chord in G was retained with the local result.

## Which instruction errors matter?

In the [substitution study](chord-rule-exchange.md) we held the generated drawing, stitch addresses and initial correspondence fixed. We used the 37 complete Program drawings and 47 complete Geometry drawings from the 303 designs. Each intervention used one construction with an 80 mm search limit, tested against 10 and 20 mm without fallback. Failures to find a solution and solutions exceeding the cap remained in the denominator. The three arms and eleven intervention conditions required 363 distinct drawing and request combinations after deduplication. The references used for substitution are unavailable to the generator.

T replaces a request of the wrong type in full, including any new operands and amount. For requests already of the correct type, D repairs only the donor direction and V only the amount. Thus V can change a number on a request that still has the wrong donor. Joint requires both verification and complete instruction recovery within tolerance.

| Program with emitted instructions, n = 37 | Verified at 10 mm | Verified at 20 mm | Joint at 20 mm |
|---|---:|---:|---:|
| Unchanged | 1 | 1 | 1 |
| T | 6 | 6 | 5 |
| D | 1 | 1 | 1 |
| T + D | 6 | 9 | 5 |
| V | 7 | 17 | 17 |
| T + V | 12 | 22 | 21 |
| D + V | 7 | 17 | 17 |
| T + D + V | 12 | 26 | 26 |

At 20 mm, averaging the verified gain over all six intervention orders assigns 98/6 of the 25 additional designs to amounts, 41/6 to type and 11/6 to direction. The same calculation for the Procedure lookup gives the largest credit to type on both Program (89/6 of 25) and Geometry (93/6 of 26). With all declarations restored, Geometry verified 28 of 47 and Program 26 of 37. The drawings overlap across images. These counts cannot be added. See [factorial results](../reports/chord_exchange_scores.csv) and [marginal credits](../reports/chord_exchange_credit.csv).

After T and D, additionally restoring only ease values, only 1.1 gather values or only other gather values gave 9, 8 and 27 verifications respectively at 20 mm. The last condition includes all 26 verified with complete restoration, but only 21 also recovered the whole program. We traced the extra verification to validation rank 351. Restoring the last ease bound from .016 to .086 let the optimizer leave 2.99 mm of directed excess. Peak motion stayed at 18.362 mm. Measured ease reached 9.386%, outside the [independent T2 check](../sewable/check/t2_seams.py) with its 1 mm pass tolerance and 8% warning limit. The cut and correspondence survived. This is a discrepancy between two tolerances. We retain the independent failure.

The intervention supports testing numerical prediction of uncommon gathers on complete Program drawings. It supplies no estimate of learnable gain. Even perfect instructions on these same drawings cannot address missing stitches on the 251 images for which neither drawing matched completely. Improving the generator's coverage is the larger open problem.

## Replay

Use the [shared environment and twice function](typed-links-results.md#replay), the [8B validation paths](paired-contour-results.md#replay) and the prior [two-proposal results](redraft-results.md#replay). On a fresh study with those upstream artifacts, run the first eight images before all 500. The [daily record](../reports/daily/2026-12-18.md) lists the sealed manifests. Keep all per-image files on the research server.

```bash
export CUDA_VISIBLE_DEVICES=""
h="$z/read_edges_1550c98c"
ex="$z/exchange_1392d8ae"
twice scripts/audit_gather_chords.py "$val" "$refs" "$lookup" "$h" "$ex" "$star"
twice scripts/draw_chord_reach.py "$val" "$draw" "$star"
twice scripts/grade_chord_reach.py "$val" "$refs" "$draw" "$lookup" "$star"
twice scripts/exchange_chord_rules.py "$val" "$refs" "$draw" "$lookup" "$star"
```

To compare the eleven published tables against the archived records without repeating optimization, use the same paths and run the following checks. The plot command rebuilds the figure from the summaries.

```bash
nice -n19 "$py" -B scripts/audit_gather_chords.py "$val" "$refs" "$lookup" "$h" "$ex" "$star" --published
nice -n19 "$py" -B scripts/grade_chord_reach.py "$val" "$refs" "$draw" "$lookup" "$star" --published
nice -n19 "$py" -B scripts/exchange_chord_rules.py "$val" "$refs" "$draw" "$lookup" "$star" --published
"$py" -B scripts/plot_chord_reach.py
```

For the ease exception, inspect the two solutions on the original validation drawing.

```bash
cx="$star/chord_exchange"
nice -n19 "$py" -B - "$cx" "$val" "$refs" <<'PY'
import sys,json
from pathlib import Path
from select_by_draft import predictions
from paired_controls import references
from score_stitch_program import parse_output,reference,checked
from close_program_balance import restore
from sewable.eval.sewability import intent_transfer
cx,val,refs=map(Path,sys.argv[1:])
i=351
data,texts=predictions(val)
case=data["cases"][i-1]
r=references([case],"val",refs)[case["garment_id"]]
p=parse_output(texts["program"][i-1],"program")[0]
grade,info=intent_transfer(p,*reference(r))
x=json.load(open(cx/("case_%03d.json"%i)))["records"]["program"]
for key in ("E_TD+nonmodal","E_TDV"):
 trial=x["solutions"][x["names"][key]]
 q=restore(p,trial["vertices"])
 report,_,_=checked(q,grade)
 print(key,report['summary']['T2'])
 print([(f["check"],f.get("value"),f.get("threshold")) for f in report["items"] if f["level"]=="T2" and f["status"]=="fail"])
 a,b=[(a,b) for a,b in zip(x["solutions"][x["names"]["E_TD+nonmodal"]]["ops"],x["solutions"][x["names"]["E_TDV"]]["ops"]) if a!=b][0]
 la,lb=[q.edge(tuple(k)).length() for k in a[1:3]]
 print("ease cap",a[3],b[3],"excess",la/(1+b[3])-lb,"ratio",la/lb-1)
PY
```
